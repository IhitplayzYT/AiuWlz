use Tensors::{autograd::Comp, dtype::Float, tensor::Tensor};
use Utilities::{device::Device::Device, random::Random::Rng};
use crate::{common::{Activation, EpochMetrics, FitOptions, Initializer, Loss, Result, invalid}, layer::Layer, layers::{attention::*,basic::*,cnn::*,positional::*,rnn::*,spec::*}, loss::{loss_comp, metrics_loss_value, one_hot}, optim::{LrScheduler, Optimizer}};

/// Similar to Pytorch Sequential api
pub struct Sequential<T: Float> {
    layers: Vec<Layer<T>>,
    embedding: Option<TokenEmbedding<T>>,
    device: Device,
    rng: Rng,
}

pub type NeuralNetwork<T> = Sequential<T>;
pub type NN<T> = Sequential<T>;

impl<T: Float> Default for Sequential<T> {
    fn default() -> Self { Self::new() }
}

impl<T: Float> Sequential<T> {

    /// Make a new Sequential object 
    pub fn new() -> Self { Self::new_on(Device::Cpu) }

    /// Make a new Sequential object  on device 
    pub fn new_on(device: Device) -> Self { Self {layers: Vec::new(),embedding: None,device,rng: Rng::seed(42)} }

    /// Init using an array of Layers
    pub fn new_from(layers:&[Layer<T>],tok_emb: Option<TokenEmbedding<T>>) -> Self{
        let device = tok_emb.as_ref().map(|embedding| embedding.weights.device()).or_else(|| layers.iter().flat_map(Layer::params).next().map(|parameter| parameter.device())).unwrap_or(Device::Cpu);
        Self {layers: layers.to_vec(),embedding: tok_emb,device,rng: Rng::seed(42)}
    }

    /// Update the seed
    pub fn set_seed(&mut self, seed: u64) {self.rng = Rng::seed(seed);}

    /// Count of the total no of Layers
    pub fn layer_count(&self) -> usize {self.layers.len() + usize::from(self.embedding.is_some())}
    
    pub fn is_empty(&self) -> bool {self.layers.is_empty() && self.embedding.is_none()}

    /// Ref to the layers
    pub fn layers(&self) -> &[Layer<T>] {&self.layers}

    /// Mutable Ref to the layers
    pub fn layers_mut(&mut self) -> &mut [Layer<T>] {&mut self.layers}

    /// Ref of the embedding layer
    pub fn embedding(&self) -> Option<&TokenEmbedding<T>> {self.embedding.as_ref()}

    /// Get the current device of obj 
    pub fn device(&self) -> Device {self.device}

    /// The input size to the Sequential layers
    pub fn input_size(&self) -> Option<usize> { 
        self.layers.iter().find_map(|l| { match l { 
                Layer::Layer(z) => z.input_size(),
                Layer::Dense(d) => Some(d.input_size()),
                Layer::Lstm(r) => Some(r.input_sz), 
                Layer::Gru(r) => Some(r.input_sz),
                Layer::MultiHeadAttention(r) => Some(r.embed_dim),
                Layer::Transformer(r) => Some(r.embed_dim),
                _ => None 
            }})
    }

    // TODO: Yet to migrate completeely the a=paramteric layers compoennt
    /// Output size of the Sequential layers:
    pub fn output_size(&self) -> Option<usize> {
        for layer in self.layers.iter().rev() {
            match layer {
                Layer::Dense(x) => return Some(x.output_size()),
                Layer::Conv1d(x) => return Some(x.out_channels),
                Layer::Conv2d(x) => return Some(x.out_channels),
                Layer::ConvTranspose1d(x) => return Some(x.out_channels),
                Layer::ConvTranspose2d(x) => return Some(x.out_channels),
                Layer::GlobalAvgPool1d | Layer::GlobalMaxPool1d | Layer::GlobalAvgPool2d | Layer::GlobalMaxPool2d => {}
                Layer::LayerNorm(x) => return Some(x.features),
                Layer::RMSNorm(x) => return Some(x.features),
                Layer::BatchNorm1d(x) => return Some(x.features),
                Layer::Flatten => return None,
                Layer::Lstm(x) => return Some(x.hidden_sz),
                Layer::Gru(x) => return Some(x.hidden_sz),
                Layer::MultiHeadAttention(x) => return Some(x.embed_dim),
                Layer::Transformer(x) => return Some(x.embed_dim),
                _ => {}
            }
        }
        if self.layers.is_empty() { self.embedding.as_ref().map(|embedding| embedding.embed_dim) } else { None }
    }

    /// Total no of trainable params in the Sequential obj
    pub fn param_count(&self) -> usize { self.params().iter().map(Tensor::numel).sum()}

    /// Vce containing containing trainable params Tensors
    pub fn params(&self) -> Vec<Tensor<T>> {
        let mut parameters = self.embedding.iter().map(|embedding| embedding.weights.clone()).collect::<Vec<_>>();
        parameters.extend(self.layers.iter().flat_map(Layer::params));
        parameters
    }

    /// Set the params [embedding_params,rest of the params sequentially] 
    pub fn set_parameters(&mut self, parameters: &[Tensor<T>]) -> Result<()> {
        let expected = self.params().len();

        if parameters.len() == expected || parameters.len() == expected-1{} else if parameters.len() != expected { return Err(invalid(format!("expected {expected} parameter tensors, got {}",parameters.len()))); }
        let mut st = 0;
        if parameters.len() == expected{
            if let Some(embedding) = &mut self.embedding {
                if parameters[0].shape() != embedding.weights.shape() || parameters[0].device() != self.device{ return Err(invalid("EMbeeding param shape or device not same")); }
                embedding.weights = parameters[0].clone();
                st = 1;
            }
        }
        for layer in &mut self.layers {
            let x = layer.params().len();
            if x > 0 {
                let t = &parameters[st..st + x];
                for p in t {
                    if p.device() != self.device { return Err(invalid("model parameters must be on the model device")); }
                }
                layer.set_params(t)?;
                st += x;
            }
        }
        Ok(())
    }


    /// Attach an embedding layer before the rest of the layers
    /// Works only when embedding layer doesnt exist of the layers are empty
    pub fn emplace_embedding(&mut self,vocabulary_size: usize,embedding_dim: usize,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        if self.embedding.is_some() || !self.layers.is_empty() { return Err(invalid("embedding must be the first and only embedding module in a sequential model")); }
        self.embedding = Some(TokenEmbedding::new(vocabulary_size,embedding_dim,initializer,rng,self.device)?);
        Ok(self)
    }

    /// Attach embedding layer but only if layers is empty     
    pub fn add_embedding(&mut self,embed: TokenEmbedding<T>) -> Result<&mut Self>{
        if !self.layers.is_empty() { return Err(invalid("embedding must be the first and only embedding module in a sequential model")); }
        self.embedding = Some(embed);
        Ok(self)
    }

    /// Attach embedding layer but will not only do so when the input size of the first layer will be equal to embed_dim
    pub fn attach_embedding(&mut self,embed: TokenEmbedding<T>) -> Result<&mut Self> {
        if embed.vocab_sz == 0 || embed.embed_dim == 0 || embed.weights.shape() != [embed.vocab_sz, embed.embed_dim] { return Err(invalid("Embedding weights must match its positive vocabulary and embedding dimensions")); }
        if let Some(expected) = self.layers.iter().find_map(Layer::input_size) {
            if expected != embed.embed_dim { return Err(invalid(format!("Embedding dimension {} does not match first layer input size {expected}", embed.embed_dim))); }
        }
        if !self.layers.is_empty() && embed.weights.device() != self.device { return Err(invalid("Embedding parameters must use the model device")); }
        if self.layers.is_empty() { self.device = embed.weights.device(); }
        self.embedding = Some(embed);
        Ok(self)
    }

    /// Adds multiple layers
    pub fn add_layers(&mut self,layers: Vec<Layer<T>>) -> Result<&mut Self>{
        for i in layers{ self.add_layer(i)?;}
        Ok(self)
    }

    /// Adds a layer to the obj
    pub fn add_layer(&mut self, layer: Layer<T>) -> Result<&mut Self> {
        let params = layer.params();
        if let Some(first) = params.first() {
            if params.iter().any(|p| p.device() != first.device()) { return Err(invalid("Layer parameters are on diff device")); }
        }

        let inited = self.embedding.is_some() || !self.layers.is_empty();
        for p in &params {
            if inited && p.device() != self.device { return Err(invalid("Layer params must use the models device")); }
        }
        if !inited && !params.is_empty() { self.device = params[0].device(); }        
        let mut last_features = None;
        for previous in self.layers.iter().rev() {
            match previous {
                Layer::Dense(d) => {last_features = Some(d.output_size());break;},
                Layer::Conv2d(d) => {last_features = Some(d.out_channels);break;},
                Layer::Conv1d(d) => {last_features = Some(d.out_channels);break;},
                Layer::ConvTranspose1d(d) => {last_features = Some(d.out_channels);break;},
                Layer::ConvTranspose2d(d) => {last_features = Some(d.out_channels);break;},
                Layer::LayerNorm(n) => {last_features = Some(n.features);break;},
                Layer::RMSNorm(n) => {last_features = Some(n.features);break;},
                Layer::BatchNorm1d(n) => {last_features = Some(n.features);break;},
                Layer::PRelu(n) => {last_features = Some(n.features);break;},
                Layer::Flatten => break,
                Layer::Lstm(d) => {last_features = Some(d.hidden_sz);break;},
                Layer::Gru(d) => {last_features = Some(d.hidden_sz);break;},
                Layer::MultiHeadAttention(d) => {last_features = Some(d.embed_dim);break;},
                Layer::Transformer(d) => {last_features = Some(d.embed_dim);break;},
                _ => {}
            }
        }

        if let (Some(last), Layer::Dense(next)) = (last_features, &layer) {
            if last != next.input_size() { return Err(invalid(format!("Input size {} does not match previous feature size {last}",next.input_size()))); }
        }

        if let (Some(last), Layer::LayerNorm(next)) = (last_features, &layer) {
            if last != next.features { return Err(invalid(format!("Layer norm features {} does not match previous feature size {last}",next.features))); }
        }

        if let (Some(last), Layer::RMSNorm(next)) = (last_features, &layer) {
            if last != next.features { return Err(invalid(format!("RMS norm features {} does not match previous feature size {last}",next.features))); }
        }

        if let (Some(last), Layer::BatchNorm1d(next)) = (last_features, &layer) {
            if last != next.features { return Err(invalid(format!("Batch norm features {} does not match previous feature size {last}",next.features))); }
        }

        if let (Some(last), Layer::Conv1d(next)) = (last_features, &layer) {
            if last != next.in_channels { return Err(invalid(format!("Convolution channels {} do not match previous feature count {last}",next.in_channels))); }
        }

        if let (Some(last), Layer::Conv2d(next)) = (last_features, &layer) {
            if last != next.in_channels { return Err(invalid(format!("Convolution channels {} do not match previous feature count {last}",next.in_channels))); }
        }

        if let (Some(last), Layer::ConvTranspose1d(next)) = (last_features, &layer) {
            if last != next.in_channels { return Err(invalid(format!("Convolution channels {} do not match previous feature count {last}",next.in_channels))); }
        }

        if let (Some(last), Layer::ConvTranspose2d(next)) = (last_features, &layer) {
            if last != next.in_channels { return Err(invalid(format!("Convolution channels {} do not match previous feature count {last}",next.in_channels))); }
        }

        if let (Some(last), Layer::Lstm(next)) = (last_features, &layer) {
            if last != next.input_sz { return Err(invalid(format!("LSTM input size {} does not match previous feature count {last}",next.input_sz))); }
        }

        if let (Some(last), Layer::Gru(next)) = (last_features, &layer) {
            if last != next.input_sz { return Err(invalid(format!("GRU input size {} does not match previous feature count {last}",next.input_sz))); }
        }

        if let (Some(last), Layer::MultiHeadAttention(next)) = (last_features, &layer) {
            if last != next.embed_dim { return Err(invalid(format!("Attention embedding size {} does not match previous feature count {last}",next.embed_dim))); }
        }

        if let (Some(last), Layer::Transformer(next)) = (last_features, &layer) {
            if last != next.embed_dim { return Err(invalid(format!("Transformer embedding size {} does not match previous feature count {last}",next.embed_dim))); }
        }

        self.layers.push(layer);
        Ok(self)
    }
    // ---------------------------------------------- Dense -----------------------------------------------

    /// Adds a Dense layer
    pub fn emplace_dense(&mut self,input_size: usize,output_size: usize,activation: Activation,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        self.add_layer(Layer::Dense(Dense::new_with_initializers(input_size,output_size,activation,initializer,Initializer::Zeros,rng,self.device)?))
    }

    /// Adds a Dense layer with defaults for Relu, KaimingUniform init
    pub fn add_dense(&mut self,input_size: usize,output_size: usize) -> Result<&mut Self> {
        let mut z = self.rng.clone();
        self.add_layer(Layer::Dense(Dense::new_with_initializers(input_size,output_size,Activation::Relu,Initializer::KaimingUniform,Initializer::Zeros,&mut z,self.device)?))
    }

    /// Adds a preinitialised Dense layer
    pub fn append_dense(&mut self,layer: Dense<T>) -> Result<&mut Self>{
        self.add_layer(Layer::Dense(layer))
    }

    // ---------------------------------------------- Conv2D -----------------------------------------------

    /// Adds a Conv2D layer
    pub fn emplace_conv2d(&mut self,in_channels: usize,out_channels: usize,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize),activation: Activation,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        self.add_layer(Layer::Conv2d(Conv2d::new(in_channels,out_channels,kernel,stride,padding,activation,initializer,rng,self.device)?))
    }

    /// Adds a Conv2D layer with defaults for Relu, KaimingUniform init
    pub fn add_conv2d(&mut self,in_channels: usize,out_channels: usize,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize)) -> Result<&mut Self> {
        let mut z = self.rng.clone();
        self.add_layer(Layer::Conv2d(Conv2d::new(in_channels,out_channels,kernel,stride,padding,Activation::Relu,Initializer::KaimingUniform,&mut z,self.device)?))
    }
    
    /// Adds a preinitialised Conv2D layer
    pub fn append_conv2d(&mut self,layer: Conv2d<T>) -> Result<&mut Self> {
        self.add_layer(Layer::Conv2d(layer))
    }


    // ---------------------------------------------- Conv1D -----------------------------------------------

    /// Adds a Conv1D layer
    pub fn emplace_conv1d(&mut self,in_channels: usize,out_channels: usize,kernel_size: usize,stride: usize,padding: usize,activation: Activation,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        self.add_layer(Layer::Conv1d(Conv1d::new(in_channels,out_channels,kernel_size,stride,padding,activation,initializer,rng,self.device)?))
    }

    /// Adds a Conv1D layer with defaults for Relu, KaimingUniform init
    pub fn add_conv1d(&mut self,in_channels: usize,out_channels: usize,kernel_size: usize,stride: usize,padding: usize) -> Result<&mut Self> {
        let mut z = self.rng.clone();
        self.add_layer(Layer::Conv1d(Conv1d::new(in_channels,out_channels,kernel_size,stride,padding,Activation::Relu,Initializer::KaimingUniform,&mut z,self.device)?))
    }

    /// Adds a preinitialised Conv1D layer
    pub fn append_conv1d(&mut self,layer: Conv1d<T>) -> Result<&mut Self> {
        self.add_layer(Layer::Conv1d(layer))
    }

    // ---------------------------------------------- ConvTranspose2D -----------------------------------------------
    /// Adds a ConvTranspose2D layer
    pub fn emplace_conv_transpose2d(&mut self,in_channels: usize,out_channels: usize,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize),activation: Activation,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        self.add_layer(Layer::ConvTranspose2d(ConvTranspose2d::new(in_channels,out_channels,kernel,stride,padding,activation,initializer,rng,self.device)?))
    }
    /// Adds a ConvTranspose2D layer
    pub fn add_conv_transpose2d(&mut self,in_channels: usize,out_channels: usize,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize)) -> Result<&mut Self> {
        let mut z = self.rng.clone();
        self.add_layer(Layer::ConvTranspose2d(ConvTranspose2d::new(in_channels,out_channels,kernel,stride,padding,Activation::Relu,Initializer::KaimingUniform,&mut z,self.device)?))
    }
    /// Adds a preinitialised ConvTranspose2D layer
    pub fn append_conv_transpose2d(&mut self,layer: ConvTranspose2d<T>) -> Result<&mut Self> { self.add_layer(Layer::ConvTranspose2d(layer)) }

    // ---------------------------------------------- ConvTranspose1D -----------------------------------------------
    /// Adds a ConvTranspose1D layer
    pub fn emplace_conv_transpose1d(&mut self,in_channels: usize,out_channels: usize,kernel_size: usize,stride: usize,padding: usize,activation: Activation,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> {
        self.add_layer(Layer::ConvTranspose1d(ConvTranspose1d::new(in_channels,out_channels,kernel_size,stride,padding,activation,initializer,rng,self.device)?))
    }
    /// Adds a ConvTranspose1D layer
    pub fn add_conv_transpose1d(&mut self,in_channels: usize,out_channels: usize,kernel_size: usize,stride: usize,padding: usize) -> Result<&mut Self> {
        let mut z = self.rng.clone();
        self.add_layer(Layer::ConvTranspose1d(ConvTranspose1d::new(in_channels,out_channels,kernel_size,stride,padding,Activation::Relu,Initializer::KaimingUniform,&mut z,self.device)?))
    }
    /// Adds a preinitialised ConvTranspose1D layer
    pub fn append_conv_transpose1d(&mut self,layer: ConvTranspose1d<T>) -> Result<&mut Self> { self.add_layer(Layer::ConvTranspose1d(layer)) }

    // ---------------------------------------------- Dropout -----------------------------------------------
    /// Adds a Dropout layer
    pub fn emplace_dropout(&mut self, probability: f64) -> Result<&mut Self> { self.add_layer(Layer::Dropout(Dropout::new(probability)?)) }
    /// Adds a Dropout layer
    pub fn add_dropout(&mut self, probability: f64) -> Result<&mut Self> { self.add_layer(Layer::Dropout(Dropout::new(probability)?)) }
    /// Adds a preinitialised Dropout layer
    pub fn append_dropout(&mut self, layer: Dropout) -> Result<&mut Self> {self.add_layer(Layer::Dropout(layer)) }

    // ---------------------------------------------- LayerNorm -----------------------------------------------
    /// Adds a LayerNorm layer
    pub fn emplace_layer_norm(&mut self, features: usize, epsilon: T) -> Result<&mut Self> { self.add_layer(Layer::LayerNorm(LayerNorm::new(features,epsilon,self.device)?)) }
    /// Adds a LayerNorm layer with eps = 1e-5
    pub fn add_layer_norm(&mut self, features: usize) -> Result<&mut Self> { self.add_layer(Layer::LayerNorm(LayerNorm::new(features,T::from_f32(1e-5),self.device)?)) }
    /// Adds a preinitialised LayerNorm layer
    pub fn append_layer_norm(&mut self,layer: LayerNorm<T>) -> Result<&mut Self> { self.add_layer(Layer::LayerNorm(layer)) }

    // ---------------------------------------------- RMSNorm -----------------------------------------------
    /// Adds a RMSNorm layer
    pub fn emplace_rms_norm(&mut self,features: usize,epsilon: T) -> Result<&mut Self> { self.add_layer(Layer::RMSNorm(RMSNorm::new(features,epsilon,self.device)?)) }
    /// Adds a RMSNorm layer with eps = 1e-5
    pub fn add_rms_norm(&mut self,features: usize) -> Result<&mut Self> { self.add_layer(Layer::RMSNorm(RMSNorm::new(features,T::from_f32(1e-5),self.device)?)) }
    /// Adds a preinitialised RMSNorm layer
    pub fn append_rms_norm(&mut self,layer: RMSNorm<T>) -> Result<&mut Self> { self.add_layer(Layer::RMSNorm(layer)) }

    // ---------------------------------------------- LayerNorm -----------------------------------------------
    /// Adds a BatchNorm1D layer
    pub fn emplace_batch_norm1d(&mut self,features: usize,epsilon: T,momentum: T) -> Result<&mut Self> { self.add_layer(Layer::BatchNorm1d(BatchNorm1d::new(features,epsilon,momentum,self.device)?)) }
    /// Adds a BatchNorm1D layer with eps = 1e-5
    pub fn add_batch_norm1d(&mut self,features: usize,momentum: T) -> Result<&mut Self> { self.add_layer(Layer::BatchNorm1d(BatchNorm1d::new(features,T::from_f32(1e-5),momentum,self.device)?)) }
    /// Adds a preinitialised BatchNorm1D layer
    pub fn append_batch_norm1d(&mut self,layer: BatchNorm1d<T>) -> Result<&mut Self> { self.add_layer(Layer::BatchNorm1d(layer)) }

    // ---------------------------------------------- Prelu -----------------------------------------------
    /// Adds a Prelu layer
    pub fn emplace_prelu(&mut self, features: usize) -> Result<&mut Self> { self.add_layer(Layer::PRelu(PRelu::new(features, self.device)?)) } 
    /// Adds a Prelu layer
    pub fn add_prelu(&mut self, features: usize) -> Result<&mut Self> { self.add_layer(Layer::PRelu(PRelu::new(features, self.device)?)) }   
    /// Adds a preinitialised Prelu layer
    pub fn append_prelu(&mut self,layer: PRelu<T>) -> Result<&mut Self> { self.add_layer(Layer::PRelu(layer)) }


    // ---------------------------------------------- Activation -----------------------------------------------
    /// Adds a Activation layer
    pub fn emplace_activation(&mut self, activation: Activation) -> Result<&mut Self> { self.add_layer(Layer::Activation(activation)) }
    /// Adds a Activation layer
    pub fn add_activation(&mut self, activation: Activation) -> Result<&mut Self> { self.add_layer(Layer::Activation(activation)) }
    /// Adds a Activation layer
    pub fn append_activation(&mut self, activation: Activation) -> Result<&mut Self> { self.add_layer(Layer::Activation(activation)) }
    
    // ---------------------------------------------- Flatten -----------------------------------------------
    /// Adds a Flatten layer
    pub fn emplace_flatten(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Flatten) }
    /// Adds a Flatten layer
    pub fn add_flatten(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Flatten) }
    /// Adds a Flatten layer
    pub fn append_flatten(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Flatten) }

    // ---------------------------------------------- Identity -----------------------------------------------
    /// Adds a Identity layer
    pub fn emplace_identity(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Identity(Identity::new())) }
    /// Adds a Identity layer
    pub fn add_identity(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Identity(Identity::new())) }
    /// Adds a preinitilised Identity layer
    pub fn append_identity(&mut self,layer: Identity) -> Result<&mut Self> { self.add_layer(Layer::Identity(layer)) }


    // ---------------------------------------------- Unflatten -----------------------------------------------
    /// Adds a Unflatten layer
    pub fn emplace_unflatten(&mut self,dim: isize,unflattened_size: Vec<usize>) -> Result<&mut Self> { self.add_layer(Layer::Unflatten(Unflatten::new(dim,unflattened_size)?)) }
    /// Adds a Unflatten layer
    pub fn add_unflatten(&mut self,dim: isize,unflattened_size: Vec<usize>) -> Result<&mut Self> { self.add_layer(Layer::Unflatten(Unflatten::new(dim,unflattened_size)?)) }
    /// Adds a preintialised Unflatten layer
    pub fn append_unflatten(&mut self,layer: Unflatten) -> Result<&mut Self> { self.add_layer(Layer::Unflatten(layer)) }

    // ---------------------------------------------- GlobalAvgPool2D -----------------------------------------------
    /// Adds a GlobalAvgPool2D layer
    pub fn emplace_global_avg_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool2d)}
    /// Adds a GlobalAvgPool2D layer
    pub fn add_global_avg_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool2d)}
    /// Adds a GlobalAvgPool2D layer
    pub fn append_global_avg_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool2d)}

    // ---------------------------------------------- GlobalMaxPool2D -----------------------------------------------
    /// Adds a GlobalMaxPool2D layer
    pub fn emplace_global_max_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool2d) }
    /// Adds a GlobalMaxPool2D layer
    pub fn add_global_max_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool2d) }
    /// Adds a GlobalMaxPool2D layer
    pub fn append_global_max_pool2d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool2d) }

    // ---------------------------------------------- GlobalAvgPool1D -----------------------------------------------
    /// Adds a GlobalAvgPool1D layer
    pub fn emplace_global_avg_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool1d) }
    /// Adds a GlobalAvgPool1D layer
    pub fn add_global_avg_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool1d) }
    /// Adds a GlobalAvgPool1D layer
    pub fn append_global_avg_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalAvgPool1d) }

    // ---------------------------------------------- GlobalMaxPool1D -----------------------------------------------
    /// Adds a GlobalMaxPool1D layer
    pub fn emplace_global_max_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool1d) }
    /// Adds a GlobalMaxPool1D layer
    pub fn add_global_max_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool1d) }
    /// Adds a GlobalMaxPool1D layer
    pub fn append_global_max_pool1d(&mut self) -> Result<&mut Self> { self.add_layer(Layer::GlobalMaxPool1d) }

    // ---------------------------------------------- MaxPool1D -----------------------------------------------
    /// Adds a MaxPool1D layer
    pub fn emplace_max_pool1d(&mut self,kernel_size: usize,stride: usize,padding: usize) -> Result<&mut Self> { self.add_layer(Layer::MaxPool1d(MaxPool1d::new(kernel_size,stride,padding)?)) }
    /// Adds a MaxPool1D layer
    pub fn add_max_pool1d(&mut self,kernel_size: usize,stride: usize,padding: usize) -> Result<&mut Self> { self.add_layer(Layer::MaxPool1d(MaxPool1d::new(kernel_size,stride,padding)?)) }
    /// Adds a preinitialised MaxPool1D layer
    pub fn append_max_pool1d(&mut self,layer: MaxPool1d) -> Result<&mut Self> { self.add_layer(Layer::MaxPool1d(layer)) }


    // ---------------------------------------------- AvgPool1D -----------------------------------------------
    /// Adds a AvgPool1D layer
    pub fn emplace_avg_pool1d(&mut self,kernel_size: usize,stride: usize,padding: usize,count_pad: bool) -> Result<&mut Self> { self.add_layer(Layer::AvgPool1d(AvgPool1d::new(kernel_size,stride,padding,count_pad)?)) }
    /// Adds a AvgPool1D layer with count_pad=True
    pub fn add_avg_pool1d(&mut self,kernel_size: usize,stride: usize,padding: usize) -> Result<&mut Self> { self.add_layer(Layer::AvgPool1d(AvgPool1d::new(kernel_size,stride,padding,true)?)) }
    /// Adds a preinitiLised AvgPool1D layer
    pub fn append_avg_pool1d(&mut self,layer: AvgPool1d) -> Result<&mut Self> { self.add_layer(Layer::AvgPool1d(layer)) }

    // ---------------------------------------------- MaxPool2D -----------------------------------------------
    /// Adds a MaxPool2D layer
    pub fn emplace_max_pool2d(&mut self,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize)) -> Result<&mut Self> { self.add_layer(Layer::MaxPool2d(MaxPool2d::new(kernel, stride, padding)?)) }
    /// Adds a MaxPool2D layer
    pub fn add_max_pool2d(&mut self,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize)) -> Result<&mut Self> { self.add_layer(Layer::MaxPool2d(MaxPool2d::new(kernel, stride, padding)?)) }
    /// Adds a preinitialised MaxPool2D layer
    pub fn append_max_pool2d(&mut self,layer: MaxPool2d) -> Result<&mut Self> { self.add_layer(Layer::MaxPool2d(layer)) }

    // ---------------------------------------------- AvgPool2D -----------------------------------------------
    /// Adds a AvgPool2D layer
    pub fn emplace_avg_pool2d(&mut self,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize),count_pad: bool) -> Result<&mut Self> { self.add_layer(Layer::AvgPool2d(AvgPool2d::new(kernel,stride,padding,count_pad)?)) }
    /// Adds a AvgPool2D layer with count_pad=True
    pub fn add_avg_pool2d(&mut self,kernel: (usize, usize),stride: (usize, usize),padding: (usize, usize)) -> Result<&mut Self> { self.add_layer(Layer::AvgPool2d(AvgPool2d::new(kernel,stride,padding,true)?)) }
    /// Adds a preinitialised AvgPool2D layer
    pub fn append_avg_pool2d(&mut self,layer: AvgPool2d) -> Result<&mut Self> { self.add_layer(Layer::AvgPool2d(layer)) }

    // ---------------------------------------------- AdaptiveMaxPool1D -----------------------------------------------
    /// Adds an AdaptiveMaxPool1D layer
    pub fn emplace_adaptive_max_pool1d(&mut self,output_size: usize) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool1d(AdaptiveMaxPool1d::new(output_size)?)) }
    /// Adds an AdaptiveMaxPool1D layer
    pub fn add_adaptive_max_pool1d(&mut self,output_size: usize) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool1d(AdaptiveMaxPool1d::new(output_size)?)) }
    /// Adds a preinitialised AdaptiveMaxPool1D layer
    pub fn append_adaptive_max_pool1d(&mut self,layer: AdaptiveMaxPool1d) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool1d(layer)) }

    // ---------------------------------------------- AdaptiveAvgPool1D -----------------------------------------------
    /// Adds an AdaptiveAvgPool1D layer
    pub fn emplace_adaptive_avg_pool1d(&mut self,output_size: usize) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool1d(AdaptiveAvgPool1d::new(output_size)?)) }
    /// Adds an AdaptiveAvgPool1D layer
    pub fn add_adaptive_avg_pool1d(&mut self,output_size: usize) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool1d(AdaptiveAvgPool1d::new(output_size)?)) }
    /// Adds a preinitialised AdaptiveAvgPool1D layer
    pub fn append_adaptive_avg_pool1d(&mut self,layer: AdaptiveAvgPool1d) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool1d(layer)) }

    // ---------------------------------------------- AdaptiveMaxPool2D -----------------------------------------------
    /// Adds an AdaptiveMaxPool2D layer
    pub fn emplace_adaptive_max_pool2d(&mut self,output_size: (usize,usize)) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool2d(AdaptiveMaxPool2d::new(output_size)?)) }
    /// Adds an AdaptiveMaxPool2D layer
    pub fn add_adaptive_max_pool2d(&mut self,output_size: (usize,usize)) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool2d(AdaptiveMaxPool2d::new(output_size)?)) }
    /// Adds a preinitialised AdaptiveMaxPool2D layer
    pub fn append_adaptive_max_pool2d(&mut self,layer: AdaptiveMaxPool2d) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveMaxPool2d(layer)) }

    // ---------------------------------------------- AdaptiveAvgPool2D -----------------------------------------------
    /// Adds an AdaptiveAvgPool2D layer
    pub fn emplace_adaptive_avg_pool2d(&mut self,output_size: (usize,usize)) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool2d(AdaptiveAvgPool2d::new(output_size)?)) }
    /// Adds an AdaptiveAvgPool2D layer
    pub fn add_adaptive_avg_pool2d(&mut self,output_size: (usize,usize)) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool2d(AdaptiveAvgPool2d::new(output_size)?)) }
    /// Adds a preinitialised AdaptiveAvgPool2D layer
    pub fn append_adaptive_avg_pool2d(&mut self,layer: AdaptiveAvgPool2d) -> Result<&mut Self> { self.add_layer(Layer::AdaptiveAvgPool2d(layer)) }


    // ---------------------------------------------- Residual -----------------------------------------------
    /// Adds a Residual layer
    pub fn emplace_residual(&mut self, layers: Vec<Layer<T>>) -> Result<&mut Self> { self.add_layer(Layer::Residual(Box::new(ResidualBlock::new(layers)?))) }
    /// Adds a Residual layer
    pub fn add_residual(&mut self, layers: Vec<Layer<T>>) -> Result<&mut Self> { self.add_layer(Layer::Residual(Box::new(ResidualBlock::new(layers)?))) }
    /// Adds a preinitialised Residual layer
    pub fn append_residual(&mut self, layer: ResidualBlock<T>) -> Result<&mut Self> { self.add_layer(Layer::Residual(Box::new(layer))) }

    // ---------------------------------------------- LSTM -----------------------------------------------
    /// Adds an LSTM layer with the selected initializer
    pub fn emplace_lstm(&mut self,input_size: usize,hidden_size: usize,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::Lstm(Lstm::new(input_size,hidden_size,initializer,rng,self.device)?)) }

    /// Adds an LSTM layer with default Xavier uniform initialization
    pub fn add_lstm(&mut self,input_size: usize,hidden_size: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::Lstm(Lstm::new(input_size,hidden_size,Initializer::XavierUniform,&mut rng,self.device)?))
    }

    /// Adds a preinitialized LSTM layer
    pub fn append_lstm(&mut self,layer: Lstm<T>) -> Result<&mut Self> { self.add_layer(Layer::Lstm(layer)) }

    // ---------------------------------------------- GRU -----------------------------------------------
    /// Adds a GRU layer with the selected initializer
    pub fn emplace_gru(&mut self,input_size: usize,hidden_size: usize,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::Gru(Gru::new(input_size,hidden_size,initializer,rng,self.device)?)) }

    /// Adds a GRU layer with default Xavier uniform initialization
    pub fn add_gru(&mut self,input_size: usize,hidden_size: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::Gru(Gru::new(input_size,hidden_size,Initializer::XavierUniform,&mut rng,self.device)?))
    }

    /// Adds a preinitialized GRU layer
    pub fn append_gru(&mut self,layer: Gru<T>) -> Result<&mut Self> { self.add_layer(Layer::Gru(layer)) }

    // ------------------------------------------- Attention --------------------------------------------
    /// Adds scaled dot-product self-attention without learned projections.
    pub fn add_attention(&mut self) -> Result<&mut Self> { self.add_layer(Layer::Attention(Attention::new())) }


    // ------------------------------------------- MultiHeadAttention --------------------------------------------
    /// Adds multi-head attention with the selected initializer
    pub fn emplace_multihead_attention(&mut self,embed_dim: usize,num_heads: usize,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::MultiHeadAttention(MultiHeadAttention::new(embed_dim,num_heads,initializer,rng,self.device)?)) }
    /// Adds multi-head attention with the selected initializer
    pub fn emplace_mh_attention(&mut self,embed_dim: usize,num_heads: usize,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::MultiHeadAttention(MultiHeadAttention::new(embed_dim,num_heads,initializer,rng,self.device)?)) }

    /// Adds multi-head attention with default Xavier uniform initialization.
    pub fn add_multihead_attention(&mut self,embed_dim: usize,num_heads: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.emplace_multihead_attention(embed_dim,num_heads,Initializer::XavierUniform,&mut rng)
    }
    /// Adds multi-head attention with default Xavier uniform initialization.
    pub fn add_mh_attention(&mut self,embed_dim: usize,num_heads: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.emplace_multihead_attention(embed_dim,num_heads,Initializer::XavierUniform,&mut rng)
    }

    /// Adds a causal multi-head attention layer with default Xavier uniform initialization.
    pub fn add_causal_multihead_attention(&mut self,embed_dim: usize,num_heads: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::MultiHeadAttention(MultiHeadAttention::new_causal(embed_dim,num_heads,Initializer::XavierUniform,&mut rng,self.device)?))
    }
    /// Adds a causal multi-head attention layer with default Xavier uniform initialization.
    pub fn add_causal_mh_attention(&mut self,embed_dim: usize,num_heads: usize) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::MultiHeadAttention(MultiHeadAttention::new_causal(embed_dim,num_heads,Initializer::XavierUniform,&mut rng,self.device)?))
    }

    /// Adds a preinitialized multi-head attention layer.
    pub fn append_multihead_attention(&mut self,layer: MultiHeadAttention<T>) -> Result<&mut Self> { self.add_layer(Layer::MultiHeadAttention(layer)) }
    /// Adds a preinitialized multi-head attention layer.
    pub fn append_mh_attention(&mut self,layer: MultiHeadAttention<T>) -> Result<&mut Self> { self.add_layer(Layer::MultiHeadAttention(layer)) }

    // ------------------------------------------- Transformer --------------------------------------------
    /// Adds a transformer encoder block with default Xavier uniform initialization.
    pub fn add_transformer_encoder(&mut self,embed_dim: usize,num_heads: usize,feedforward_dim: usize,dropout: f64) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::Transformer(TransformerEncoderLayer::new(embed_dim,num_heads,feedforward_dim,dropout,Initializer::XavierUniform,&mut rng,self.device)?))
    }
    /// Adds a transformer encoder block with default Xavier uniform initialization.
    pub fn add_transformer(&mut self,embed_dim: usize,num_heads: usize,feedforward_dim: usize,dropout: f64) -> Result<&mut Self> {
        let mut rng = self.rng.clone();
        self.add_layer(Layer::Transformer(TransformerEncoderLayer::new(embed_dim,num_heads,feedforward_dim,dropout,Initializer::XavierUniform,&mut rng,self.device)?))
    }

    /// Adds sinusoidal position embedding transforn to [batch, sequence, embed_dim] inputs
    pub fn add_sinusoidal_positional_encoding(&mut self) -> Result<&mut Self> { self.add_layer(Layer::SinusoidalPositionalEncoding(SinusoidalPositionalEncoding::new())) }
    /// Adds sinusoidal position embedding transforn to [batch, sequence, embed_dim] inputs
    pub fn add_sin_encoder(&mut self) -> Result<&mut Self> { self.add_layer(Layer::SinusoidalPositionalEncoding(SinusoidalPositionalEncoding::new())) }

    /// Adds rotary positional encoding (RoPE) with the default frequency base.
    pub fn add_rotary_positional_encoding(&mut self) -> Result<&mut Self> { self.add_layer(Layer::RotaryPositionalEncoding(RotaryPositionalEncoding::new())) }
    /// Adds rotary positional encoding with a custom frequency base.
    pub fn add_rope(&mut self, base: f64) -> Result<&mut Self> { self.add_layer(Layer::RotaryPositionalEncoding(RotaryPositionalEncoding::new_with_base(base)?)) }

    /// Adds a transformer encoder block with the selected initializer.
    pub fn emplace_transformer_encoder(&mut self,embed_dim: usize,num_heads: usize,feedforward_dim: usize,dropout: f64,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::Transformer(TransformerEncoderLayer::new(embed_dim,num_heads,feedforward_dim,dropout,initializer,rng,self.device)?)) }
    /// Adds a transformer encoder block with the selected initializer.
    pub fn emplace_transformer(&mut self,embed_dim: usize,num_heads: usize,feedforward_dim: usize,dropout: f64,initializer: Initializer,rng: &mut Rng) -> Result<&mut Self> { self.add_layer(Layer::Transformer(TransformerEncoderLayer::new(embed_dim,num_heads,feedforward_dim,dropout,initializer,rng,self.device)?)) }

    /// Adds a preinitialized transformer encoder block.
    pub fn append_transformer_encoder(&mut self,layer: TransformerEncoderLayer<T>) -> Result<&mut Self> { self.add_layer(Layer::Transformer(layer)) }
    /// Adds a preinitialized transformer encoder block.
    pub fn append_transformer(&mut self,layer: TransformerEncoderLayer<T>) -> Result<&mut Self> { self.add_layer(Layer::Transformer(layer)) }

    /// Inference fwd
    /// Dropout layer is disabled and layernorm use running stats 
    pub fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        self.validate_input(input)?;
        let mut value = input.clone();
        for layer in &self.layers { value = layer.forward(&value)?; }
        Ok(value)
    }

    /// Same as forward
    pub fn predict(&self, input: &Tensor<T>) -> Result<Tensor<T>> { self.forward(input) }

    /// Predict the class
    pub fn predict_classes(&self, input: &Tensor<T>) -> Result<Tensor<i32>> {
        if self.output_size().unwrap_or(0) < 2 {return Err(invalid("predict_classes require at least 2 outputs"));}
        Ok(self.forward(input)?.argmax(-1, false)?)
    }

    /// Returns the accuracy of predictions of the network for the input
    pub fn accuracy(&self, input: &Tensor<T>, target: &Tensor<T>) -> Result<f64> {
        let pred = self.predict_classes(input)?;
        let exp = target.argmax(-1, false)?;
        Ok(pred.eq_t(&exp)?.sum_all()? as f64 / input.shape()[0] as f64)
    }

    /// Run a batch of integer token sequences with embedding.
    pub fn forward_tokens(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>> {
        let embedding = self.embedding.as_ref().ok_or_else(|| invalid("No embedding layer found"))?;
        if token_ids.ndim() != 2 || token_ids.shape()[0] == 0 || token_ids.shape()[1] == 0 { return Err(invalid("Token input must have shape [batch, sequence] with non zero dims")); }
        if token_ids.device() != self.device { return Err(invalid("Token id and model params must be on same dev")); }
        let embedded = embedding.forward(token_ids)?;
        if self.layers.is_empty() { Ok(embedded) } else { self.forward(&embedded) }
    }

    /// Same as forward_tokens
    pub fn predict_tokens(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>> { self.forward_tokens(token_ids) }

    /// Forward, autograd backward, then optim update for one mini-batch.
    pub fn train_on_batch(&mut self,input: &Tensor<T>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>) -> Result<T> {
        self.validate_dataset_pair(input, target)?;
        self.train_graph_on_batch(Comp::constant(input.clone()),target,loss,optim,Vec::new())
    }

    /// Train 1 batch of token id with shape [batch, sequence, ...] or preflattened [batch * sequence, ...]
    pub fn train_tokens_on_batch(&mut self,token_ids: &Tensor<i32>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>) -> Result<T> {
        let embedding = self.embedding.as_ref().ok_or_else(|| invalid("No embedding layer found"))?;
        if token_ids.ndim() != 2 || token_ids.shape()[0] == 0 || token_ids.shape()[1] == 0 { return Err(invalid("Input must have shape: [batch, sequence] with non zero dims")); }
        if token_ids.device() != self.device { return Err(invalid("Token id and model have to be on same device")); }
        if token_ids.device() != embedding.weights.device() { return Err(invalid("Token ids and embedding weight have to be on same device")); }
        let (batch, seq) = (token_ids.shape()[0], token_ids.shape()[1]);
        let indices = validate_token_indices(token_ids, embedding.vocab_sz)?;
        let weights = embedding.weights.clone();
        let embed_dim = embedding.embed_dim;
        let pfx = [batch, seq];
        let target = if target.shape().starts_with(&pfx) {
            target.clone()
        } else if target.shape().first() == Some(&(batch * seq)) {
            let mut sequence_shape = vec![batch as isize, seq as isize];
            sequence_shape.extend(target.shape()[1..].iter().map(|&d| d as isize));
            target.reshape(&sequence_shape)?
        } else {
            return Err(invalid("Targets must start with [batch, seq] or have a flattened token count [batch * seq,...]"));
        };
        target.same_device(&weights)?;
        let embedding_node = Comp::leaf(weights);
        let graph = embedding_node.index_select(0, &indices)?.reshape(&[batch as isize, seq as isize, embed_dim as isize])?;
        self.train_graph_on_batch(graph, &target, loss, optim, vec![embedding_node])
    }

    // internal use for doing backprop comp from the layers    
    fn train_graph_on_batch(&mut self,mut graph: Comp<T>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,mut param_comps: Vec<Comp<T>>) -> Result<T> {
        for layer in &mut self.layers {
            let (next, params) = layer.forward_graph(&graph, true, &mut self.rng)?;
            graph = next;
            param_comps.extend(params);
        }
        let loss_node = if graph.ndim() == 3 && matches!(loss, Loss::CategoricalCrossEntropy | Loss::CategoricalCrossEntropyWithLogits) {
            let (batch, seq, classes) = (graph.shape()[0], graph.shape()[1], graph.shape()[2]);
            let flat_graph = graph.reshape(&[(batch * seq) as isize, classes as isize])?;
            let flat_target = target.reshape(&[(batch * seq) as isize, classes as isize])?;
            loss_comp(&flat_graph, &flat_target, loss)?
        } else {
            loss_comp(&graph, target, loss)?
        };
        let loss_data = loss_node.item()?;
        loss_node.backward()?;
        let mut grads = Vec::with_capacity(param_comps.len());
        for node in param_comps{ grads.push(node.grad().ok_or_else(|| invalid("autograd did not produce a parameter gradient"))?); }
        let mut params = self.params();
        optim.update(&mut params, &grads)?;
        self.set_parameters(&params)?;
        Ok(loss_data)
    }

    /// Fit using normal layer pass, with no scheduler
    pub fn fit(&mut self,input: &Tensor<T>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions) -> Result<Vec<EpochMetrics>> { self.fit_with(input, target, loss, optim, options, None) }

    /// Fit using the provided scheduler and optimsier
    pub fn fit_with(&mut self,input: &Tensor<T>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions,mut scheduler: Option<&mut LrScheduler<T>>) -> Result<Vec<EpochMetrics>> {
        self.validate_dataset_pair(input, target)?;
        if options.epochs == 0 || options.batch_size == 0 { return Err(invalid("Epochs and batch size must be non zero")); }
        let mut rng = Rng::seed(options.seed);
        let mut indices: Vec<usize> = (0..input.shape()[0]).collect();
        let mut hist = Vec::with_capacity(options.epochs);
        for e in 0..options.epochs {
            if let Some(schedule) = scheduler.as_deref_mut() { schedule.step(e, optim)?; }
            // Shuffle data at start of each epoch 
            if options.shuffle { for i in (1..indices.len()).rev() { indices.swap(i, (rng.uniform() * (i + 1) as f64) as usize); } }
            let mut w_loss = 0.0;
            let mut seen = 0usize;
            for batch in indices.chunks(options.batch_size) {
                let x = input.index_select(0, batch)?;
                let y = target.index_select(0, batch)?;
                let v = self.train_on_batch(&x, &y, loss, optim)?;
                w_loss += v.to_f64() * batch.len() as f64; // weighted loss
                seen += batch.len();
            }
            hist.push(EpochMetrics {epoch: e + 1,loss: w_loss / seen as f64,samples: seen});
        }
        Ok(hist)
    }

    /// Fit using the provided scheduler and optimsier
    pub fn fit_with_sched(&mut self,input: &Tensor<T>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions,scheduler: &mut LrScheduler<T>) -> Result<Vec<EpochMetrics>> { self.fit_with(input, target, loss, optim, options, Some(scheduler)) }

    /// Fit tokens using provided sched and optim
    pub fn fit_tok_with(&mut self,token_ids: &Tensor<i32>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions,mut scheduler: Option<&mut LrScheduler<T>>) -> Result<Vec<EpochMetrics>> {
        if self.embedding.is_none() { return Err(invalid("No embedding layer")); }
        if token_ids.ndim() != 2 || token_ids.shape()[0] == 0 || token_ids.shape()[1] == 0 {return Err(invalid("Tokens must have shape [batch, sequence] with non zero dimsm"));}
        if target.ndim() < 2 || target.shape()[0] != token_ids.shape()[0] || target.shape()[1] != token_ids.shape()[1]{ return Err(invalid("Target must have [batch, sequence] leading dims"));}
        if token_ids.device() != self.device { return Err(invalid("Token ids and model params must be on the same dev")); }
        if options.epochs == 0 || options.batch_size == 0 { return Err(invalid("Epochs and batch size must be non zero"));}
        let embedding_weights = self.embedding.as_ref().ok_or_else(|| invalid("No embedding layer "))?.weights.clone();
        target.same_device(&embedding_weights)?;
        let mut rng = Rng::seed(options.seed);
        let mut indices: Vec<usize> = (0..token_ids.shape()[0]).collect();
        let tok_per_seq = token_ids.shape()[1];
        let mut hist = Vec::with_capacity(options.epochs);
        for e in 0..options.epochs {
            if let Some(schedule) = scheduler.as_deref_mut() { schedule.step(e, optim)?; }
            // Shuffle data every epoch
            if options.shuffle { for i in (1..indices.len()).rev() { indices.swap(i,  (rng.uniform() * (i + 1) as f64) as usize); } }
            let mut w_loss = 0.0;
            let mut n_tok = 0usize;
            let mut n_seq = 0usize;
            for batch in indices.chunks(options.batch_size) {
                let x = token_ids.index_select(0, batch)?;
                let y = target.index_select(0, batch)?;
                let tok_cnt = batch.len() * tok_per_seq;
                let v = self.train_tokens_on_batch(&x, &y, loss, optim)?;
                w_loss += v.to_f64() * tok_cnt as f64;
                n_tok += tok_cnt;
                n_seq += batch.len();
            }
            hist.push(EpochMetrics {epoch: e + 1,loss: w_loss / n_tok as f64,samples: n_seq});
        }
        Ok(hist)
    }

    /// Fits token without sched
    pub fn fit_tok(&mut self,token_ids: &Tensor<i32>,target: &Tensor<T>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions) -> Result<Vec<EpochMetrics>> { self.fit_tok_with(token_ids, target, loss, optim, options, None) }


    /// Fits token class index using sched and loss
    pub fn fit_tok_classidx_with(&mut self,token_ids: &Tensor<i32>,labels: &Tensor<i32>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions,scheduler: Option<&mut LrScheduler<T>>) -> Result<Vec<EpochMetrics>> {
        if !matches!(loss,Loss::CategoricalCrossEntropy | Loss::CategoricalCrossEntropyWithLogits) { return Err(invalid("CCELoss required for fitting classes")); }
        if token_ids.ndim() != 2 || labels.shape() != token_ids.shape() { return Err(invalid("Labels and token id shape must be [batch, seq]")); }
        self.fit_tok_with(token_ids, &one_hot::<T>(labels,self.output_size().ok_or_else(|| invalid("Network has no output"))?, self.device)?, loss, optim, options, scheduler)
    }
    
    /// Fits token class index without sched using CCELoss
    pub fn fit_tok_classidx(&mut self,token_ids: &Tensor<i32>,labels: &Tensor<i32>,optim: &mut Optimizer<T>,options: &FitOptions) -> Result<Vec<EpochMetrics>> { self.fit_tok_classidx_with(token_ids,labels,Loss::CategoricalCrossEntropy,optim,options,None) }


    /// Fit input taht is categorical using loss
    pub fn fit_classidx_with(&mut self,input: &Tensor<T>,labels: &Tensor<i32>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions) -> Result<Vec<EpochMetrics>> {
        if !matches!(loss,Loss::CategoricalCrossEntropy | Loss::CategoricalCrossEntropyWithLogits) { return Err(invalid("CCELoss required for class idx fitting")); }
        if labels.ndim() != 1 || labels.shape()[0] != input.shape().first().copied().unwrap_or(0) { return Err(invalid("Labels and input must have shape [batch]")); }
        self.fit(input, &one_hot::<T>(labels, self.output_size().ok_or_else(|| invalid("Network has no output"))?, self.device)?, loss, optim, options)
    }

    /// Fit input that is catgorical using CCELoss
    pub fn fit_classidx(&mut self,input: &Tensor<T>,labels: &Tensor<i32>,optim: &mut Optimizer<T>,options: &FitOptions) -> Result<Vec<EpochMetrics>> { self.fit_classidx_with(input,labels,Loss::CategoricalCrossEntropy,optim,options) }


    /// Fit input that is catgorical using a schedule
    pub fn fit_classidx_with_sched(&mut self,input: &Tensor<T>,labels: &Tensor<i32>,loss: Loss,optim: &mut Optimizer<T>,options: &FitOptions,scheduler: &mut LrScheduler<T>) -> Result<Vec<EpochMetrics>> {
        if !matches!(loss,Loss::CategoricalCrossEntropy | Loss::CategoricalCrossEntropyWithLogits) { return Err(invalid("CCELoss required for class idx fitting")); }
        if labels.ndim() != 1 || labels.shape()[0] != input.shape().first().copied().unwrap_or(0) { return Err(invalid("Labels and input must have shape [batch]")); }
        self.fit_with_sched(input,&one_hot::<T>(labels,self.output_size().ok_or_else(|| invalid("network has no output layer"))?, self.device)?, loss, optim, options, scheduler)
    }

    pub fn eval_classidx(&self,input: &Tensor<T>,labels: &Tensor<i32>,loss: Loss) -> Result<T> {
        if !matches!(loss,Loss::CategoricalCrossEntropy | Loss::CategoricalCrossEntropyWithLogits) { return Err(invalid("Class idx eval is only for CCELoss")); }
        let classes = self.output_size().ok_or_else(|| invalid("Network has no output"))?;
        if labels.ndim() != 1 || labels.shape()[0] != input.shape().first().copied().unwrap_or(0) { return Err(invalid("Class labels and input must have shape [batch]")); }
        self.eval(input, &one_hot::<T>(labels, classes, self.device)?, loss)
    }

    pub fn eval(&self, input: &Tensor<T>, target: &Tensor<T>, loss: Loss) -> Result<T> {
        self.validate_dataset_pair(input, target)?;
        metrics_loss_value(&self.forward(input)?, target, loss)
    }

    /// Validates if input is proper to the sequential api
    pub fn validate_input(&self, input: &Tensor<T>) -> Result<()> {
        if self.layers.is_empty() { return Err(invalid("Network is empty")); }
        if input.ndim() < 2 || input.shape()[0] == 0 { return Err(invalid("Network must have batch and one param dim atleast")); }
        if input.device() != self.device { return Err(invalid(format!("Input on {}, but model is on {}",input.device(),self.device))); }
        Ok(())
    }

    /// Validates input and target pair
    pub fn validate_dataset_pair(&self, input: &Tensor<T>, target: &Tensor<T>) -> Result<()> {
        self.validate_input(input)?;
        if target.shape().first() != input.shape().first() { return Err(invalid("No of samples/batches isnt same for input and target")); }
        input.same_device(target)?;
        Ok(())
    }


}
