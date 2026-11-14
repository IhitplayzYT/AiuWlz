use Tensors::{autograd::Comp, dtype::Float, tensor::Tensor};
use Utilities::{device::Device::Device, random::Random::Rng};

use crate::{
    Activation, Initializer, Result,
    common::invalid,
    layer::apply_activation,
    layers::basic::{Dense, LayerNorm},
};

/// Normal Attention
/// Inputs: [batch, idx, features]
#[derive(Clone, Copy, Debug, Default)]
pub struct Attention;
pub type SelfAttention = Attention;

impl Attention {
    pub fn new() -> Self { Self }

    /// Fwd pass softmax((Q * K_T)/ sqrt(key_feature)) * V
    pub fn forward<T: Float>(&self, query: &Tensor<T>, key: &Tensor<T>, value: &Tensor<T>) -> Result<Tensor<T>> { Ok(Self::forward_graph(&Comp::constant(query.clone()), &Comp::constant(key.clone()), &Comp::constant(value.clone()))?.data()) }

    pub fn forward_graph<T: Float>(query: &Comp<T>, key: &Comp<T>, value: &Comp<T>) -> Result<Comp<T>> {
        if query.ndim() != 3 || key.ndim() != 3 || value.ndim() != 3 { return Err(invalid("Attention expects Q,K,V of shape [batch, idx, features]")); }
        let (qs, ks, vs) = (query.shape(), key.shape(), value.shape());
        if qs[0] != ks[0] || ks[0] != vs[0] || ks[1] != vs[1] || ks[2] != qs[2] { return Err(invalid("Attention batch,  K,V , or Q,K dims do not match")); }
        query.data().same_device(&key.data())?;
        query.data().same_device(&value.data())?;
        let w = query.matmul(&key.transpose(1, 2)?)?.div_scalar(T::from_f64((qs[2] as f64).sqrt()))?.softmax(-1)?;
        w.matmul(value).map_err(Into::into)
    }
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


fn validate_sequence<T: Float>(input: &Comp<T>, features: usize, name: &str) -> Result<()> {
    if input.ndim() != 3 || input.shape()[1] == 0 || input.shape()[2] != features { return Err(invalid(format!("{name} expects [batch, idx, {features}], got {:?}", input.shape()))); }
    Ok(())
}

fn dense_graph_with_params<T: Float>(input: &Comp<T>, dense: &Dense<T>) -> Result<(Comp<T>, Comp<T>, Comp<T>)> {
    let w = Comp::leaf(dense.weights.clone());
    let b = Comp::leaf(dense.bias.clone());
    Ok((apply_activation(&input.matmul(&w)?.add(&b)?, dense.activation)?, w, b))
}

