use std::{env, error::Error};
use NeuralNets::{Activation, Initializer, RotaryPositionalEncoding};
use NeuralNets::layers::{attention::TransformerEncoderLayer, basic::LayerNorm, spec::TokenEmbedding};
use Tensors::{autograd::Comp, dtype::Float, tensor::Tensor};
use Utilities::{device::Device::Device, random::Random::Rng};

#[derive(Clone, Debug)]
struct Gpt3Config {
    vocab_size: usize,
    max_seq_len: usize,
    layers: usize,
    heads: usize,
    width: usize,
}

impl Gpt3Config {
    fn std_gpt() -> Self {Self { vocab_size: 50_257, max_seq_len: 2_048, layers: 12, heads: 12, width: 768 }}

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.vocab_size == 0 || self.max_seq_len == 0 || self.layers == 0 || self.heads == 0 || self.width == 0 { return Err("GPT dimensions must all be positive".into()); }
        if self.width % self.heads != 0 || (self.width / self.heads) % 2 != 0 { return Err("width must divide evenly across heads, with an even head dimension for RoPE".into()); }
        Ok(())
    }
}

struct Gpt3<T: Float> {
    config: Gpt3Config,
    token_embedding: TokenEmbedding<T>,
    blocks: Vec<TransformerEncoderLayer<T>>,
    rope: RotaryPositionalEncoding,
    final_norm: LayerNorm<T>,
    device: Device,
}

impl<T: Float> Gpt3<T> {
    fn new(config: Gpt3Config, device: Device, rng: &mut Rng) -> Result<Self, Box<dyn Error>> {
        config.validate()?;
        let token_embedding = TokenEmbedding::new(config.vocab_size, config.width, Initializer::Normal, rng, device)?;
        let mut blocks = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            let mut block = TransformerEncoderLayer::new(config.width,config.heads,config.width * 4,0.0,Initializer::XavierUniform,rng,device)?;
            block.ffn_in.activation = Activation::Gelu;
            block.attention.causal = true;
            blocks.push(block);
        }
        Ok(Self {config: config.clone(),token_embedding,blocks,rope: RotaryPositionalEncoding::new(),final_norm: LayerNorm::new(config.width, T::from_f64(1e-5), device)?,device})
    }

    /// Input: [batch, seq]
    /// Output: [batch, seq , vocab_size].
    fn forward(&self, token_ids: &Tensor<i32>) -> Result<Tensor<T>, Box<dyn Error>> {
        if token_ids.ndim() != 2 || token_ids.shape()[0] == 0 || token_ids.shape()[1] == 0 {return Err("GPT expects non-empty token IDs shaped [batch, sequence]".into());}
        if token_ids.shape()[1] > self.config.max_seq_len { return Err(format!("sequence length exceeds configured maximum {}", self.config.max_seq_len).into()); }
        if token_ids.device() != self.device { return Err("token IDs and model must be on the same device".into()); }
        let mut hidden = self.token_embedding.forward(token_ids)?;
        for block in &self.blocks {
            hidden = block.forward_graph_with_rope(&Comp::constant(hidden), false, &mut Rng::seed(0), Some(&self.rope))?.0.data();
        }
        let hidden = hidden.layer_norm(self.final_norm.epsilon)?.mul(&self.final_norm.weight)?.add(&self.final_norm.bias)?;
        // Tie the output projection to the token embedding matrix.
        Ok(hidden.matmul(&self.token_embedding.weights.transpose(0, 1)?)?)
    }

    fn param_count(&self) -> usize { self.token_embedding.weights.numel() + self.blocks.iter().map(TransformerEncoderLayer::param_count).sum::<usize>() + self.final_norm.param_count() }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = Rng::seed(7);
    let model = Gpt3::<f32>::new( if env::args().any(|arg| arg == "--gpt3-125m") {Gpt3Config::std_gpt()} else {Gpt3Config { vocab_size: 256, max_seq_len: 128, layers: 2, heads: 4, width: 128 }}, Device::Cpu, &mut rng)?;
    let token_ids = Tensor::from_vec(vec![1_i32, 42, 17, 9], &[1, 4])?;
    let logits = model.forward(&token_ids)?;
    println!("GPT-style decoder: {} transformer blocks, {} parameters", model.blocks.len(), model.param_count());
    println!("Input shape: [1, 4]; logits shape: {:?}", logits.shape());
    Ok(())
}
