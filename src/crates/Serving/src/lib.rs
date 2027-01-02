use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, RwLock};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub id: Option<String>,
    pub input: Value,
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
}

impl Request {
    pub fn new(input: impl Into<Value>) -> Self { Self {id: None,input: input.into(),metadata: HashMap::new()} }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_metadata(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.metadata.insert(k.into(), v.into());
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    pub id: Option<String>,
    pub output: Value,
    pub elapsed_micros: u128,
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
}

/// Description for discovery and health endpoints
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceInfo {
    pub name: String,
    pub kind: String,
    pub version: Option<String>,
    pub description: Option<String>,
}

impl InstanceInfo {
    pub fn new(name: impl Into<String>, kind: impl Into<String>) -> Self { Self {name: name.into(),kind: kind.into(),version: None,description: None} }

    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = Some(version.into());
        self
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }
}

#[derive(Debug)]
pub enum ServingError {
    DuplicateInstance(String),
    InstanceNotFound(String),
    InvalidRequest(String),
    Invocation(String),
    PoisonedRegistry,
}

impl fmt::Display for ServingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateInstance(name) => {write!(f, "serving instance '{name}' is already registered")}
            Self::InstanceNotFound(name) => write!(f, "serving instance '{name}' was not found"),
            Self::InvalidRequest(message) => write!(f, "invalid serving request: {message}"),
            Self::Invocation(message) => write!(f, "serving instance failed: {message}"),
            Self::PoisonedRegistry => write!(f, "serving registry lock was poisoned"),
        }
    }
}
impl std::error::Error for ServingError {}
pub type ServingResult<T> = Result<T, ServingError>;

/// A callable instance for normal fns
pub trait ServingInstance: Send + Sync + 'static {
    fn info(&self) -> InstanceInfo;
    fn invoke(&self,input: Value,request_metadata: &HashMap<String, Value>) -> ServingResult<Value>;
}

/// A model interface for models
pub trait Model: Send + Sync + 'static {
    fn info(&self) -> InstanceInfo;
    fn predict(&self, input: Value) -> ServingResult<Value>;
}

/// Interface Model as servable instanc3
pub struct ModelInstance<M>(pub M);
impl<M: Model> ServingInstance for ModelInstance<M> {
    fn info(&self) -> InstanceInfo {self.0.info()}
    fn invoke(&self,input: Value,_request_metadata: &HashMap<String, Value>,) -> ServingResult<Value> { self.0.predict(input) }
}

/// Middleware
pub trait RequestPolicy: Send + Sync + 'static {
    fn apply(&self, request: Request) -> ServingResult<Request>;
}
impl<F> RequestPolicy for F where F: Fn(Request) -> ServingResult<Request> + Send + Sync + 'static{ fn apply(&self, request: Request) -> ServingResult<Request> {self(request)} }

// Main pollable server instance
#[derive(Default)]
pub struct Server {
    instances: RwLock<HashMap<String, Arc<dyn ServingInstance>>>,
    policies: RwLock<Vec<Arc<dyn RequestPolicy>>>,
}

impl Server {
    pub fn new() -> Self { Self::default() }

    pub fn register<I: ServingInstance>(&self,name: impl Into<String>,instance: I) -> ServingResult<()> { self.register_shared(name, Arc::new(instance)) }

    pub fn register_shared(&self,name: impl Into<String>,instance: Arc<dyn ServingInstance>) -> ServingResult<()> {
        let name = name.into();
        let mut instances = self.instances.write().map_err(|_| ServingError::PoisonedRegistry)?;
        if instances.contains_key(&name) {return Err(ServingError::DuplicateInstance(name));}
        instances.insert(name, instance);
        Ok(())
    }

    pub fn register_model<M: Model>(&self, name: impl Into<String>, model: M) -> ServingResult<()> { self.register(name, ModelInstance(model)) }

    /// Register function/closure
    pub fn register_typed<I, O, F>(&self, info: InstanceInfo, handler: F) -> ServingResult<()>
    where I: serde::de::DeserializeOwned + Send + Sync + 'static, O: Serialize + Send + Sync + 'static, F: Fn(I) -> ServingResult<O> + Send + Sync + 'static{
        let name = info.name.clone();
        self.register(name, TypedInstance::new(info, handler))
    }

    pub fn add_policy<P: RequestPolicy>(&self, policy: P) -> ServingResult<()> {
        self.policies.write().map_err(|_| ServingError::PoisonedRegistry)?.push(Arc::new(policy));
        Ok(())
    }

    pub fn serve(&self, instance_name: &str, mut request: Request) -> ServingResult<Response> {
        let policies = self.policies.read().map_err(|_| ServingError::PoisonedRegistry)?.clone();
        for policy in policies {request = policy.apply(request)?;}
        let instance = self.instances.read().map_err(|_| ServingError::PoisonedRegistry)?.get(instance_name).cloned().ok_or_else(|| ServingError::InstanceNotFound(instance_name.to_owned()))?;
        let id = request.id.clone();
        let metadata = request.metadata;
        let started = Instant::now();
        let output = instance.invoke(request.input, &metadata)?;
        Ok(Response {id,output,elapsed_micros: started.elapsed().as_micros(),metadata})
    }

    pub fn list_instances(&self) -> ServingResult<Vec<InstanceInfo>> {
        let instances = self.instances.read().map_err(|_| ServingError::PoisonedRegistry)?;
        let mut info: Vec<_> = instances.iter().map(|(name, instance)| {
                let mut info = instance.info();
                info.name = name.clone();
                info
            }).collect();
        info.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(info)
    }

    pub fn contains(&self, name: &str) -> ServingResult<bool> {Ok(self.instances.read().map_err(|_| ServingError::PoisonedRegistry)?.contains_key(name))}
}


/// Helper for JSON compatible API.
pub struct TypedInstance<I, O, F> {
    info: InstanceInfo,
    handler: F,
    _types: std::marker::PhantomData<fn(I) -> O>,
}

impl<I, O, F> TypedInstance<I, O, F> { pub fn new(info: InstanceInfo, handler: F) -> Self { Self {info,handler,_types: std::marker::PhantomData} } }

impl<I, O, F> ServingInstance for TypedInstance<I, O, F>
where I: serde::de::DeserializeOwned + Send + Sync + 'static, O: Serialize + Send + Sync + 'static, F: Fn(I) -> ServingResult<O> + Send + Sync + 'static{
    fn info(&self) -> InstanceInfo { self.info.clone() }

    fn invoke(&self,input: Value,_request_metadata: &HashMap<String, Value>) -> ServingResult<Value> {
        let input = serde_json::from_value(input).map_err(|error| ServingError::InvalidRequest(error.to_string()))?;
        let output = (self.handler)(input)?;
        serde_json::to_value(output).map_err(|error| ServingError::Invocation(error.to_string()))
    }
}