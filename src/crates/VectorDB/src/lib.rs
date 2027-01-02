use std::{collections::HashMap, sync::{Arc, Mutex}, time::{Duration, Instant}};
use qdrant_client::{Payload, Qdrant, QdrantError};
use qdrant_client::config::CompressionEncoding;
use qdrant_client::qdrant::{CollectionOperationResponse, CreateCollection, CreateCollectionBuilder,CreateFieldIndexCollectionBuilder, DeleteFieldIndexCollectionBuilder, DeletePayloadPointsBuilder,DeletePointsBuilder, Distance, FieldType, GetPointsBuilder, PointId, PointStruct,PointsIdsList, PointsOperationResponse, SetPayloadPointsBuilder,QueryPoints, QueryPointsBuilder, ScoredPoint, UpdateCollection, UpsertPointsBuilder,VectorParamsBuilder};
use serde_json::Value;
use Tensors::{dtype::Float, tensor::Tensor};
pub use qdrant_client;
pub use qdrant_client::qdrant;

/// Errors returned by this wrapper.
#[derive(Debug, thiserror::Error)]
pub enum VectorDbError {
    #[error("Qdrant request failed: {0}")]
    Qdrant(#[from] QdrantError),
    #[error("Tensor op failed: {0}")]
    Tensor(#[from] Tensors::error::TensorError),
    #[error("Expected rank 1 or 2 tensors, got {0:?}")]
    InvalidTensorShape(Vec<usize>),
    #[error("Vector data contains nan/inf")]
    NonFiniteVector,
    #[error("Point id count ({ids}) does not match vector count ({vectors})")]
    IdCountMismatch { ids: usize, vectors: usize },
}
pub type Result<T> = std::result::Result<T, VectorDbError>;

#[derive(Clone, Debug)]
pub struct VectorDbConfig {
    pub url: String,
    pub api_key: Option<String>,
    pub timeout: Option<Duration>,
    pub connect_timeout: Option<Duration>,
    pub compression: bool,
    pub pool_size: Option<usize>,
    pub check_connection: bool,
    pub keep_alive_interval: Option<Duration>,
    pub headers: Vec<(String, String)>,
}

impl VectorDbConfig {
    /// Init a new vdb conf
    pub fn new(url: impl Into<String>) -> Self {Self { url: url.into(), api_key: None, timeout: None, connect_timeout: None, compression: false, pool_size: None, check_connection: false, keep_alive_interval: None, headers: Vec::new() }}
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self { self.api_key = Some(api_key.into()); self }
    pub fn timeout(mut self, timeout: Duration) -> Self { self.timeout = Some(timeout); self }
    pub fn connect_timeout(mut self, timeout: Duration) -> Self { self.connect_timeout = Some(timeout); self }
    pub fn compression(mut self, enabled: bool) -> Self { self.compression = enabled; self }
    pub fn pool_size(mut self, size: usize) -> Self { self.pool_size = Some(size); self }
    pub fn check_connection(mut self, enabled: bool) -> Self { self.check_connection = enabled; self }
    pub fn keep_alive_interval(mut self, interval: Option<Duration>) -> Self { self.keep_alive_interval = interval; self }
    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self { self.headers.push((key.into(), value.into())); self }
    /// Finaliise trhe conn
    pub fn build(self) -> Result<VectorDb> {
        let mut builder = Qdrant::from_url(&self.url);
        if let Some(x) = self.api_key { builder = builder.api_key(x); }
        if let Some(x) = self.timeout { builder = builder.timeout(x); }
        if let Some(x) = self.connect_timeout { builder = builder.connect_timeout(x); }
        if self.compression { builder = builder.compression(Some(CompressionEncoding::Gzip)); }
        if let Some(x) = self.pool_size { builder = builder.pool_size(x); }
        if self.check_connection { builder = builder.check_connection(); }
        builder = builder.keep_alive_interval(self.keep_alive_interval);
        for (k, v) in self.headers { builder = builder.header(k,v); }
        Ok(VectorDb { client: Arc::new(builder.build()?), cache: None })
    }
}

#[derive(Clone, Debug)]
pub struct SearchHit {
    pub id: Option<PointId>,
    pub score: f32,
    pub payload: Value,
    pub vectors: Option<qdrant_client::qdrant::VectorsOutput>,
}
impl From<ScoredPoint> for SearchHit { fn from(point: ScoredPoint) -> Self { Self {id: point.id,score: point.score,payload: Value::Object(point.payload.into_iter().map(|(k, v)| (k, v.into_json())).collect()),vectors: point.vectors} } }

#[derive(Clone)]
struct CachedSearch { inserted: Instant, hits: Arc<Vec<SearchHit>> }

/// Thread safe TTL bounded query cache
#[derive(Clone)]
pub struct SearchCache {
    ttl: Duration,
    capacity: usize,
    entries: Arc<Mutex<HashMap<String, CachedSearch>>>,
}

impl SearchCache {
    pub fn new(capacity: usize, ttl: Duration) -> Self {Self { ttl, capacity, entries: Arc::new(Mutex::new(HashMap::new())) }}
    pub fn clear(&self) { if let Ok(mut entries) = self.entries.lock() { entries.clear(); } }
    pub fn len(&self) -> usize { self.entries.lock().map(|e| e.len()).unwrap_or(0) }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    fn get(&self, key: &str) -> Option<Arc<Vec<SearchHit>>> {
        let mut ent = self.entries.lock().ok()?;
        if ent.get(key).is_some_and(|entry| entry.inserted.elapsed() >= self.ttl) { ent.remove(key); }
        ent.get(key).map(|entry| entry.hits.clone())
    }

    fn insert(&self, key: String, hits: Arc<Vec<SearchHit>>) {
        if self.capacity == 0 { return; }
        if let Ok(mut ent) = self.entries.lock() {
            ent.retain(|_, entry| entry.inserted.elapsed() < self.ttl);
            if ent.len() >= self.capacity && !ent.contains_key(&key) {
                if let Some(oldest) = ent.iter().min_by_key(|(_, e)| e.inserted).map(|(k, _)| k.clone()) { entries.remove(&oldest); }
            }
            ent.insert(key, CachedSearch { inserted: Instant::now(), hits });
        }
    }
}

#[derive(Clone)]
pub struct VectorDb {
    client: Arc<Qdrant>,
    cache: Option<SearchCache>,
}

impl VectorDb {
    pub fn connect(url: impl Into<String>) -> Result<Self> { VectorDbConfig::new(url).build() }
    pub fn client(&self) -> &Qdrant { &self.client }
    pub fn with_cache(mut self, cache: SearchCache) -> Self { self.cache = Some(cache); self }
    pub fn cache(&self) -> Option<&SearchCache> { self.cache.as_ref() }
    pub fn clear_cache(&self) { if let Some(cache) = &self.cache { cache.clear(); } }
    pub async fn create_collection(&self, name: impl Into<String>, dimensions: u64, distance: Distance) -> Result<CollectionOperationResponse> {Ok(self.client.create_collection(CreateCollectionBuilder::new(name).vectors_config(VectorParamsBuilder::new(dimensions, distance))).await?)}

    /// Create a collection with Qdrant configuration using CreateCollectionBuilder
    pub async fn create_collection_configured(&self, request: impl Into<CreateCollection>) -> Result<CollectionOperationResponse> {Ok(self.client.create_collection(request).await?)}
    pub async fn update_collection(&self, request: impl Into<UpdateCollection>) -> Result<CollectionOperationResponse> {
        let res = self.client.update_collection(request).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn list_collections(&self) -> Result<qdrant_client::qdrant::ListCollectionsResponse> {Ok(self.client.list_collections().await?)}
    pub async fn delete_collection(&self, name: impl Into<String>) -> Result<CollectionOperationResponse> {
        let res = self.client.delete_collection(name.into()).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn collection_exists(&self, name: impl Into<String>) -> Result<bool> {Ok(self.client.collection_exists(name.into()).await?)}

    /// Create a payload index ,indextype: (keyword, integer,float, geo, text, boolean, uuid)
    pub async fn create_payload_index(&self, collection: impl Into<String>, field: impl Into<String>, field_type: FieldType) -> Result<PointsOperationResponse> {
        let res = self.client.create_field_index(CreateFieldIndexCollectionBuilder::new(collection, field, field_type)).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn delete_payload_index(&self, collection: impl Into<String>, field: impl Into<String>) -> Result<PointsOperationResponse> {
        let res = self.client.delete_field_index(DeleteFieldIndexCollectionBuilder::new(collection, field)).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn get_points(&self, collection: impl Into<String>, ids: impl Into<Vec<PointId>>, with_payload: bool, with_vectors: bool) -> Result<qdrant_client::qdrant::GetResponse> {Ok(self.client.get_points(GetPointsBuilder::new(collection, ids).with_payload(with_payload).with_vectors(with_vectors)).await?)}
    pub async fn delete_point_ids(&self, collection: impl Into<String>, ids: impl Into<Vec<PointId>>) -> Result<PointsOperationResponse> {
        let res = self.client.delete_points(DeletePointsBuilder::new(collection).points(ids).wait(true)).await?;
        self.clear_cache();
        Ok(res)
    }
    /// Delete points using qdrant selector
    pub async fn delete_points(&self, request: impl Into<qdrant_client::qdrant::DeletePoints>) -> Result<PointsOperationResponse> {
        let res = self.client.delete_points(request).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn set_payload(&self, collection: impl Into<String>, ids: impl Into<Vec<PointId>>, payload: Value) -> Result<PointsOperationResponse> {
        let payload = Payload::try_from(payload)?;
        let selector = PointsIdsList { ids: ids.into() };
        let res = self.client.set_payload(SetPayloadPointsBuilder::new(collection, payload).points_selector(selector).wait(true)).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn delete_payload_fields(&self, collection: impl Into<String>, ids: impl Into<Vec<PointId>>, fields: impl Into<Vec<String>>) -> Result<PointsOperationResponse> {
        let selector = PointsIdsList { ids: ids.into() };
        let res = self.client.delete_payload(DeletePayloadPointsBuilder::new(collection, fields).points_selector(selector).wait(true)).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn query_points(&self, request: impl Into<QueryPoints>) -> Result<qdrant_client::qdrant::QueryResponse> {Ok(self.client.query(request).await?)}
    /// Qdrant cursor
    pub async fn scroll_points(&self, request: impl Into<qdrant_client::qdrant::ScrollPoints>) -> Result<qdrant_client::qdrant::ScrollResponse> {Ok(self.client.scroll(request).await?)}
    pub async fn count_points(&self, request: impl Into<qdrant_client::qdrant::CountPoints>) -> Result<qdrant_client::qdrant::CountResponse> {Ok(self.client.count(request).await?)}
    pub async fn upsert_tensor<T: Float>(&self, collection: impl Into<String>, ids: &[u64], vectors: &Tensor<T>, payloads: Option<Vec<Value>>) -> Result<()> {
        let shape = vectors.shape();
        if shape.len() != 2 { return Err(VectorDbError::InvalidTensorShape(shape.to_vec())); }
        let (count, dimensions) = (shape[0], shape[1]);
        if ids.len() != count { return Err(VectorDbError::IdCountMismatch { ids: ids.len(), vectors: count }); }
        if let Some(ref p) = payloads { if p.len() != count { return Err(VectorDbError::IdCountMismatch { ids: p.len(), vectors: count }); } }
        let data = vectors.to_vec()?;
        let mut points = Vec::with_capacity(count);
        for row in 0..count {
            let vector: Vec<f32> = data[row * dimensions..(row + 1) * dimensions].iter().map(|x| x.to_f64() as f32).collect();
            if vector.iter().any(|x| !x.is_finite()) { return Err(VectorDbError::NonFiniteVector); }
            let payload = payloads.as_ref().and_then(|p| p.get(row)).cloned().unwrap_or_else(|| Value::Object(Default::default()));
            let payload = Payload::try_from(payload)?;
            points.push(PointStruct::new(ids[row], vector, payload));
        }
        self.client.upsert_points(UpsertPointsBuilder::new(collection, points)).await?;
        self.clear_cache();
        Ok(())
    }
    pub async fn upsert_points_chunked(&self, request: impl Into<qdrant_client::qdrant::UpsertPoints>, chunk_size: usize) -> Result<PointsOperationResponse> {
        let res = self.client.upsert_points_chunked(request, chunk_size).await?;
        self.clear_cache();
        Ok(res)
    }
    pub async fn search_tensor<T: Float>(&self, collection: impl Into<String>, query: &Tensor<T>, limit: u64, with_payload: bool) -> Result<Vec<SearchHit>> {
        let shape = query.shape();
        if shape.len() != 1 { return Err(VectorDbError::InvalidTensorShape(shape.to_vec())); }
        let vector: Vec<f32> = query.to_vec()?.iter().map(|x| x.to_f64() as f32).collect();
        if vector.iter().any(|x| !x.is_finite()) { return Err(VectorDbError::NonFiniteVector); }
        self.search(collection, vector, limit, with_payload).await
    }

    pub async fn search(&self, collection: impl Into<String>, vector: Vec<f32>, limit: u64, with_payload: bool) -> Result<Vec<SearchHit>> {self.search_with_options(collection, vector, limit, with_payload, false).await}

    /// Search with payload and vector return selection.
    pub async fn search_with_options(&self, collection: impl Into<String>, vector: Vec<f32>, limit: u64, with_payload: bool, with_vectors: bool) -> Result<Vec<SearchHit>> {
        if vector.iter().any(|x| !x.is_finite()) { return Err(VectorDbError::NonFiniteVector); }
        let collection = collection.into();
        let key = cache_key(&collection, &vector, limit, with_payload, with_vectors);
        if let Some(cache) = &self.cache { if let Some(hits) = cache.get(&key) { return Ok((*hits).clone()); } }
        let res = self.client.query(QueryPointsBuilder::new(&collection).query(vector).limit(limit).with_payload(with_payload).with_vectors(with_vectors)).await?;
        let hits: Vec<SearchHit> = res.result.into_iter().map(SearchHit::from).collect();
        if let Some(cache) = &self.cache { cache.insert(key, Arc::new(hits.clone())); }
        Ok(hits)
    }
}

fn cache_key(collection: &str, vector: &[f32], limit: u64, with_payload: bool, with_vectors: bool) -> String {
    let mut k = format!("{collection}\0{limit}\0{with_payload}\0{with_vectors}\0");
    for value in vector { k.push_str(&format!("{:08x}", value.to_bits())); }
    k
}

/// Conversion helper
pub fn tensor_from_vector(vector: Vec<f32>) -> std::result::Result<Tensor<f32>, Tensors::error::TensorError> {Tensor::from_1d(vector)}
