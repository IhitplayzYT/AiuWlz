use Tensors::{autograd::Comp, dtype::Float, tensor::Tensor};
use Utilities::{device::Device::Device, random::Random::Rng};

use crate::{
    Activation, Initializer, Result,
    common::invalid,
    layer::apply_activation,
    layers::basic::{Dense, LayerNorm},
    layers::positional::RotaryPositionalEncoding,
};

/// Normal Attention
/// Inputs: [batch, idx, features]
#[derive(Clone, Copy, Debug, Default)]
pub struct Attention;
pub type SelfAttention = Attention;

impl Attention {
    /// Make a new Attention layer
    pub fn new() -> Self { Self }

    /// Fwd pass softmax((Q * K_T)/ sqrt(key_feature)) * V
    pub fn forward<T: Float>(&self, query: &Tensor<T>, key: &Tensor<T>, value: &Tensor<T>) -> Result<Tensor<T>> { Ok(Self::forward_graph(&Comp::constant(query.clone()), &Comp::constant(key.clone()), &Comp::constant(value.clone()))?.data()) }

    /// Comp graph cvreation
    pub fn forward_graph<T: Float>(query: &Comp<T>, key: &Comp<T>, value: &Comp<T>) -> Result<Comp<T>> {
        if query.ndim() != 3 || key.ndim() != 3 || value.ndim() != 3 { return Err(invalid("Attention expects Q,K,V of shape [batch, idx, features]")); }
        let (qs, ks, vs) = (query.shape(), key.shape(), value.shape());
        if qs[0] != ks[0] || ks[0] != vs[0] || ks[1] != vs[1] || ks[2] != qs[2] { return Err(invalid("Attention batch,  K,V , or Q,K dims do not match")); }
        query.data().same_device(&key.data())?;
        query.data().same_device(&value.data())?;
        let w = query.matmul(&key.transpose(1, 2)?)?.div_scalar(T::from_f64((qs[2] as f64).sqrt()))?.softmax(-1)?;
        w.matmul(value).map_err(Into::into)
    }
    
    /// No of trainable params
    pub fn param_count(&self) -> usize { 0 }
}

/// Multi head attention with learned Q, K, V, and output projections
/// Input: [batch, idx, embed_dim]
#[derive(Clone, Debug)]
pub struct MultiHeadAttention<T: Float> {
    pub embed_dim: usize,
    pub n_heads: usize,
    pub causal: bool,
    pub q: Dense<T>,
    pub k: Dense<T>,
    pub v: Dense<T>,
    pub output: Dense<T>,
}
pub type MultiheadAttention<T> = MultiHeadAttention<T>;
pub type MHAttention<T> = MultiHeadAttention<T>;
pub type MHA<T> = MultiHeadAttention<T>;

impl<T: Float> MultiHeadAttention<T> {
    /// No causal mask
    pub fn new(embed_dim: usize, num_heads: usize, initializer: Initializer, rng: &mut Rng, device: Device) -> Result<Self> { Self::new_with_causal(embed_dim, num_heads, initializer, rng, device, false) }

    /// With causal mask
    pub fn new_causal(embed_dim: usize, num_heads: usize, initializer: Initializer, rng: &mut Rng, device: Device) -> Result<Self> { Self::new_with_causal(embed_dim, num_heads, initializer, rng, device, true) }
    
    fn new_with_causal(embed_dim: usize, n_heads: usize, initializer: Initializer, rng: &mut Rng, device: Device, causal: bool) -> Result<Self> {
        if embed_dim == 0 || n_heads == 0 || embed_dim % n_heads != 0 { return Err(invalid("MultiHeadAttention requires non zero embed_dim divisible by n_heads")); }
        let mut proj = || Dense::new_with_initializers(embed_dim, embed_dim, Activation::None, initializer, Initializer::Zeros, rng, device);
        Ok(Self { embed_dim, n_heads, causal, q: proj()?, k: proj()?, v: proj()?, output: proj()? })
    }

    /// Fwd pass
    pub fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> { Ok(self.forward_graph(&Comp::constant(input.clone()))?.0.data()) }

    /// Fwd pass backprop graph
    pub fn forward_graph(&self, input: &Comp<T>) -> Result<(Comp<T>, Vec<Comp<T>>)> {
        self.forward_graph_with_rope(input, None)
    }

    /// Fwd pass with rotary positional encoding applied to the query and key projections.
    pub fn forward_graph_with_rope(&self, input: &Comp<T>, rope: Option<&RotaryPositionalEncoding>) -> Result<(Comp<T>, Vec<Comp<T>>)> {
        validate(input, self.embed_dim, "MultiHeadAttention")?;
        input.data().same_device(&self.q.weights)?;
        let (q, qw, qb) = dense_graph(input, &self.q)?;
        let (k, kw, kb) = dense_graph(input, &self.k)?;
        let (v, vw, vb) = dense_graph(input, &self.v)?;
        let (batch, idx, head_dim) = (input.shape()[0], input.shape()[1], self.embed_dim / self.n_heads);
        // Convert from [batch,idx,embed_dim] to [batch,head_idx,idx,head_size] // where embed_dim = n_head * head_size
        let split_heads = |x: Comp<T>| -> Result<Comp<T>> {
            x.reshape(&[batch as isize, idx as isize, self.n_heads as isize, head_dim as isize])?.permute(&[0, 2, 1, 3])
        };
        let apply_rope = |x: Comp<T>| -> Result<Comp<T>> {
            let x = split_heads(x)?;
            if let Some(rope) = rope {
                if head_dim % 2 != 0 { return Err(invalid("RoPE requires an even attention head dimension")); }
                let x = x.reshape(&[(batch * self.n_heads) as isize, idx as isize, head_dim as isize])?;
                Ok(rope.forward_graph(&x)?.reshape(&[batch as isize, self.n_heads as isize, idx as isize, head_dim as isize])?)
            } else { Ok(x) }
        };
        let q = apply_rope(q)?;
        let k = apply_rope(k)?;
        let v = split_heads(v)?;
        // attention softmax(q * k_T / root(d)) * v
        let mut scores = q.matmul(&k.transpose(2, 3)?)?.div_scalar(T::from_f64((head_dim as f64).sqrt()))?; // [batch,head_idx,idx,idx]
        if self.causal {
            let mask = Tensor::ones(&[idx,idx]).tril(0)?.to_device(input.data().device())?;
            let mask = Comp::constant(mask.reshape(&[1, 1, idx as isize, idx as isize])?.expand(&[batch, self.n_heads, idx,idx])?); // Convert the mask from [ idx,idx] to [batch,head_idx,idx,idx]
            let VLARGE = T::from_f64(-1.0e9);
            // apply mask and set the causal masked out values to vbery non negative number for softmax to zero those out since e^vlarge_neg = 0 so sofmtax prob = 0/smthn+0 = 0
            scores = scores.mul(&mask)?.add(&Comp::constant(Tensor::ones(&[batch, self.n_heads, idx, idx]).to_device(input.data().device())?.sub(&mask.data())?.mul_scalar(VLARGE)?))?;
        }
        let attention= scores.softmax(-1)?.matmul(&v)?.permute(&[0, 2, 1, 3])?.reshape(&[batch as isize, idx as isize, self.embed_dim as isize])?; // Convert back to input dim
        let (result, ow, ob) = dense_graph(&attention, &self.output)?;
        Ok((result, vec![qw, qb, kw, kb, vw, vb, ow, ob]))
    }

    /// Get params of MHA
    pub fn params(&self) -> Vec<Tensor<T>> { [&self.q, &self.k, &self.v, &self.output].into_iter().flat_map(|d| [d.weights.clone(), d.bias.clone()]).collect() }

    /// Set the params
    pub fn set_params(&mut self, params: &[Tensor<T>]) -> Result<()> {
        if params.len() != 8 { return Err(invalid("MultiHeadAttention requires 8 param tensors")); }
        for (i, projection) in [&mut self.q, &mut self.k, &mut self.v, &mut self.output].into_iter().enumerate() { projection.set_parameters(&params[i * 2..i * 2 + 2])?; }
        Ok(())
    }

    /// No of trainable params
    pub fn param_count(&self) -> usize { self.params().iter().map(Tensor::numel).sum() }
}

/// Transformer: Attention and a FFN
#[derive(Clone, Debug)]
pub struct TransformerEncoderLayer<T: Float> {
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub attention: MultiHeadAttention<T>,
    pub ffn_in: Dense<T>,
    pub ffn_out: Dense<T>,
    pub norm_attention: LayerNorm<T>,
    pub norm_ffn: LayerNorm<T>,
    pub dropout: f64,
}
pub type TransformerLayer<T> = TransformerEncoderLayer<T>;
pub type TransformerBlock<T> = TransformerEncoderLayer<T>;
pub type Transformer<T> = TransformerEncoderLayer<T>;

impl<T: Float> TransformerEncoderLayer<T> {

    /// Creates a new TransformerEncoder
    pub fn new(embed_dim: usize, num_heads: usize, ffn_dim: usize, dropout: f64, initializer: Initializer, rng: &mut Rng, device: Device) -> Result<Self> {
        if ffn_dim == 0 || !dropout.is_finite() || !(0.0..1.0).contains(&dropout) { return Err(invalid("Transformer ffn_dim must be positive and dropout in [0, 1)")); }
        // FFN: in -> relu -> out
        Ok(Self {embed_dim, ffn_dim,attention: MultiHeadAttention::new(embed_dim, num_heads, initializer, rng, device)?,ffn_in: Dense::new_with_initializers(embed_dim, ffn_dim, Activation::Relu, initializer, Initializer::Zeros, rng, device)?,ffn_out: Dense::new_with_initializers(ffn_dim, embed_dim, Activation::None, initializer, Initializer::Zeros, rng, device)?,norm_attention: LayerNorm::new(embed_dim, T::from_f64(1e-5), device)?,norm_ffn: LayerNorm::new(embed_dim, T::from_f64(1e-5), device)?,dropout})
    }

    /// Fwd pass
    pub fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> { Ok(self.forward_graph(&Comp::constant(input.clone()), false, &mut Rng::seed(0))?.0.data()) }

    /// Input is Postional embeeding
    /// in -> MHA -> Layernorn(MHA+in) -> FFN -> Layernorm(Layernorn(MHA+in)+FFN) 
    pub fn forward_graph(&self, input: &Comp<T>, training: bool, rng: &mut Rng) -> Result<(Comp<T>, Vec<Comp<T>>)> {
        self.forward_graph_with_rope(input, training, rng, None)
    }

    /// GPT-style forward pass with RoPE applied to Q/K before causal attention.
    pub fn forward_graph_with_rope(&self, input: &Comp<T>, training: bool, rng: &mut Rng, rope: Option<&RotaryPositionalEncoding>) -> Result<(Comp<T>, Vec<Comp<T>>)> {
        validate(input, self.embed_dim, "Transformer")?;
        let (attention, mut params) = self.attention.forward_graph_with_rope(input, rope)?;
        let attention = apply_dropout(&attention, self.dropout, training, rng)?;
        let x = layer_norm_graph(&input.add(&attention)?, &self.norm_attention, &mut params)?;
        let (ffn, fw, fb) = dense_graph(&x, &self.ffn_in)?;
        params.extend([fw, fb]);
        let ffn = apply_dropout(&ffn, self.dropout, training, rng)?;
        let (ffn, fw, fb) = dense_graph(&ffn, &self.ffn_out)?;
        params.extend([fw, fb]);
        let ffn = apply_dropout(&ffn, self.dropout, training, rng)?;
        let ret = layer_norm_graph(&x.add(&ffn)?, &self.norm_ffn, &mut params)?;
        Ok((ret, params))
    }

    /// Get the params as Vec of tensor
    pub fn params(&self) -> Vec<Tensor<T>> {
        let mut params = self.attention.params();
        params.extend([self.norm_attention.weight.clone(), self.norm_attention.bias.clone(), self.ffn_in.weights.clone(), self.ffn_in.bias.clone(), self.ffn_out.weights.clone(), self.ffn_out.bias.clone(), self.norm_ffn.weight.clone(), self.norm_ffn.bias.clone()]);
        params
    }

    /// Set the params
    pub fn set_params(&mut self, params: &[Tensor<T>]) -> Result<()> {
        if params.len() != 16 { return Err(invalid("TransformerEncoder requires 16 param tensors")); }
        self.attention.set_params(&params[..8])?;
        set_norm(&mut self.norm_attention, &params[8..10])?;
        self.ffn_in.set_parameters(&params[10..12])?;
        self.ffn_out.set_parameters(&params[12..14])?;
        set_norm(&mut self.norm_ffn, &params[14..16])
    }

    /// No of trainable params
    pub fn param_count(&self) -> usize { self.params().iter().map(Tensor::numel).sum() }
}

fn validate<T: Float>(input: &Comp<T>, features: usize, name: &str) -> Result<()> { if input.ndim() != 3 || input.shape()[1] == 0 || input.shape()[2] != features { return Err(invalid(format!("{name} expects [batch, idx, {features}], got {:?}", input.shape()))); } else {Ok(())}}

fn dense_graph<T: Float>(input: &Comp<T>, dense: &Dense<T>) -> Result<(Comp<T>, Comp<T>, Comp<T>)> {
    let (w,b) = (Comp::leaf(dense.weights.clone()),Comp::leaf(dense.bias.clone()));
    Ok((apply_activation(&input.matmul(&w)?.add(&b)?, dense.activation)?, w, b))
}

fn layer_norm_graph<T: Float>(input: &Comp<T>, norm: &LayerNorm<T>, params: &mut Vec<Comp<T>>) -> Result<Comp<T>> {
    let (w,b) = (Comp::leaf(norm.weight.clone()),Comp::leaf(norm.bias.clone()));
    params.extend([w.clone(), b.clone()]);
    Ok(input.layer_norm(norm.epsilon)?.mul(&w)?.add(&b)?)
}

fn apply_dropout<T: Float>(input: &Comp<T>, probability: f64, training: bool, rng: &mut Rng) -> Result<Comp<T>> {
    if !training || probability == 0.0 { return Ok(input.clone()); }
    let data = input.data();
    let rnd = Tensor::<T>::rand(data.shape(), rng).to_device(data.device())?;
    let mask = rnd.gt(&Tensor::scalar(T::from_f64(probability)).to_device(data.device())?)?.mul_scalar(T::from_f64(1.0 / (1.0 - probability)))?;
    input.mul(&Comp::constant(mask)).map_err(Into::into)
}

fn set_norm<T: Float>(norm: &mut LayerNorm<T>, params: &[Tensor<T>]) -> Result<()> {
    if params.len() != 2 || params[0].shape() != norm.weight.shape() || params[1].shape() != norm.bias.shape() { return Err(invalid("Transformer layer norm parameter shape mismatch")); }
    params[0].same_device(&params[1])?;
    if params[0].device() != norm.weight.device() { return Err(invalid("Transformer params and layer must be on same device")); }
    norm.weight = params[0].clone();
    norm.bias = params[1].clone();
    Ok(())
}
