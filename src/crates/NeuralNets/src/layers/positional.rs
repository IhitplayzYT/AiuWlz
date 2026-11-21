use Tensors::{dtype::Float, tensor::Tensor};
use Utilities::device::Device::Device;
use crate::{Result, common::invalid};

/// SinosidualPositionalEmbeddings
/// Input: [batch, sequence, features]
#[derive(Clone, Copy, Debug, Default)]
pub struct SinusoidalPositionalEncoding;
pub type PositionalEncoding = SinusoidalPositionalEncoding;
pub type PosEncoder = SinusoidalPositionalEncoding;
pub type SinePosEncoder = SinusoidalPositionalEncoding;

impl SinusoidalPositionalEncoding {
    pub fn new() -> Self { Self }

    pub fn forward<T: Float>(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        if input.ndim() != 3 || input.shape().iter().any(|&dim| dim == 0) { return Err(invalid("SinusoidalPositionalEncoding expects inputs of shape [batch, idx, features]")); }
        let (idx, embed_dim) = (input.shape()[1], input.shape()[2]);
        let positions = Self::encode::<T>(idx, embed_dim, input.device())?;
        input.add(&positions).map_err(Into::into)
    }

    pub fn encode<T: Float>(seq_len: usize, embed_dim: usize, device: Device) -> Result<Tensor<T>> {
        if seq_len == 0 || embed_dim == 0 { return Err(invalid("SinosidualPositionalEncoding seq_len and embed dims must be non zero")); }
        let mut ret = Vec::with_capacity(seq_len * embed_dim);
        for pos in 0..seq_len {
            for dim in 0..embed_dim {
                let pair = dim / 2;
                let angle = pos as f64 / 10000_f64.powf((2 * pair) as f64 / embed_dim as f64);
                let v = if dim & 1 == 0 { angle.sin() } else { angle.cos() };
                ret.push(T::from_f64(v));
            }
        }
        Tensor::from_vec(ret, &[1, seq_len, embed_dim])?.to_device(device).map_err(Into::into)
    }

    pub fn param_count(&self) -> usize { 0 }
}


/// Rotary positional encoding
/// Input: [batch, sequence, features]
#[derive(Clone, Copy, Debug)]
pub struct RotaryPositionalEncoding {
    pub base: f64,
}

pub type RotaryEncoding = RotaryPositionalEncoding;
pub type RotEncoder = RotaryPositionalEncoding;
pub type Rope = RotaryPositionalEncoding;
pub type RoPE = RotaryPositionalEncoding;

impl RotaryPositionalEncoding {
    pub fn new() -> Self { Self { base: 10_000.0 } }

    pub fn new_with_base(base: f64) -> Result<Self> {
        if !base.is_finite() || base <= 0.0 { return Err(invalid("RotaryPositionalEncoding base must be finite and positive")); }
        Ok(Self { base })
    }

    pub fn forward<T: Float>(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        validate_rope_input(input.shape())?;
        let idx = input.shape()[1];
        let embed_dim = input.shape()[2];
        let factors = Self::encode_with_base(idx, embed_dim, self.base, input.device())?;
        rotate(input, &factors, false).map_err(Into::into)
    }

    pub fn encode<T: Float>(seq_len: usize,embed_dim: usize,device: Device) -> Result<Tensor<T>> {Self::encode_with_base(seq_len, embed_dim, 10_000.0, device)}

    pub fn encode_with_base<T: Float>(seq_len: usize,embed_dim: usize,base: f64,device: Device) -> Result<Tensor<T>> {
        if seq_len == 0 || embed_dim == 0 || embed_dim % 2 != 0 { return Err(invalid("RotaryPositionalEncoding requires positive seq_len and an even embed_dim")); }
        if !base.is_finite() || base <= 0.0 { return Err(invalid("RotaryPositionalEncoding base has be finite and positive")); }
        let half_dim = embed_dim / 2;
        let mut vals = Vec::with_capacity(seq_len * embed_dim);
        for pos in 0..seq_len {
            let mut cos_values = Vec::with_capacity(half_dim);
            let mut sin_values = Vec::with_capacity(half_dim);
            for i in 0..half_dim {
                let exponent = (2 * i) as f64 / embed_dim as f64;
                let angle = pos as f64 / base.powf(exponent);
                cos_values.push(T::from_f64(angle.cos()));
                sin_values.push(T::from_f64(angle.sin()));
            }
            vals.extend(cos_values);
            vals.extend(sin_values);
        }
        Tensor::from_vec(vals, &[1, seq_len, embed_dim])?.to_device(device).map_err(Into::into)
    }

    pub fn forward_graph<T: Float>(&self,input: &Tensors::autograd::Comp<T>) -> Result<Tensors::autograd::Comp<T>> {
        validate_rope_input(&input.shape())?;
        let idx = input.shape()[1];
        let embed_dim = input.shape()[2];
        let factors = Self::encode_with_base(idx,embed_dim,self.base,input.data().device())?;
        let out = rotate(&input.data(), &factors, false)?;
        Ok(Tensors::autograd::Comp::from_op(out,vec![input.clone()],move |grad| Ok(vec![Some(rotate(grad, &factors, true)?)])))
    }

    pub fn param_count(&self) -> usize { 0 }
}

impl Default for RotaryPositionalEncoding { fn default() -> Self { Self::new() }}

fn validate_rope_input(shape: &[usize]) -> Result<()> {
    if shape.len() != 3 || shape.iter().any(|&dim| dim == 0) || shape[2] % 2 != 0 { return Err(invalid("RotaryPositionalEncoding expects non empty input of shape [batch, sequence, even_features]")); }
    Ok(())
}

/// Rotate paired halves
/// The inverse flag is fo transpose
fn rotate<T: Float>(input: &Tensor<T>,factors: &Tensor<T>,inverse: bool) -> Tensors::error::Result<Tensor<T>> {
    input.same_device(factors)?;
    let (batch, idx, dim) = (input.shape()[0], input.shape()[1], input.shape()[2]);
    let half_dim = dim / 2;
    let vals = input.to_vec()?;
    let factors = factors.to_vec()?;
    let mut ret = vec![T::zero(); vals.len()];
    for b in 0..batch {
        for pos in 0..idx {
            for i in 0..half_dim {
                let a = (b * idx + pos) * dim + i;
                let b = a + half_dim;
                let cos = factors[pos*dim + i];
                let mut sin = factors[pos*dim + half_dim + i];
                if inverse { sin = -sin;}
                ret[a] = vals[a] * cos - vals[b]*sin;
                ret[b] = vals[a]* sin + vals[b] * cos;
            }
        }
    }
    Tensor::from_vec(ret, &[batch, idx, dim])?.to_device(input.device())
}