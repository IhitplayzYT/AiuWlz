use Tensors::{dtype::Float, tensor::Tensor};
use Utilities::device::Device::Device;
use crate::{Result, common::invalid};

/// SinosidualPositionalEmbeddings
/// Input: [batch, sequence, features]
#[derive(Clone, Copy, Debug, Default)]
pub struct SinusoidalPositionalEncoding;
pub type PositionalEncodding = SinusoidalPositionalEncoding;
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
