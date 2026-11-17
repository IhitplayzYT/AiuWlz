use std::{collections::HashMap,env,error::Error,path::PathBuf};

use Dataloader::images::{class_directories, load_split};
use NeuralNets::{Activation, FitOptions, Initializer, Loss, NeuralNetwork, Optimizer};
use Tensors::tensor::Tensor;
use Utilities::{device::Device::Device, random::Random::Rng};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args.len() > 6 {
        eprintln!("Usage: cargo run -- <train_dir> <test_dir> [epochs] [batch_size] [cuda:N|cpu]");
        eprintln!("Expected folders: <root>/<class_name>/<image files>");
        return Ok(());
    }
    let train_root = PathBuf::from(&args[1]);
    let test_root = PathBuf::from(&args[2]);
    let epochs = parse_arg(&args, 3, 5, "epochs")?;
    let batch_size = parse_arg(&args, 4, 16, "batch size")?;
    let device = Device::from(args.get(5).map(String::as_str).unwrap_or("cuda:0"));
    if epochs == 0 || batch_size == 0 { return Err("epochs and batch size must be greater than zero".into()); }

    let class_names = class_directories(&train_root)?;
    if class_names.len() < 2 { return Err(format!("expected at least two class subdirectories in {}",train_root.display()).into()); }
    let class_to_id: HashMap<String, usize> = class_names.iter().enumerate().map(|(id, name)| (name.clone(), id)).collect();

    println!("Classes: {}", class_names.join(", "));
    println!("Loading training images from {}", train_root.display());
    let (train_images, train_labels) = load_split(&train_root, &class_to_id)?;
    println!("Loading test images from {}", test_root.display());
    let (test_images, test_labels) = load_split(&test_root, &class_to_id)?;
    let train_x = Tensor::<f32>::stack(&train_images.iter().collect::<Vec<_>>(), 0)?.to_device(device)?;
    let train_y = one_hot(&train_labels, class_names.len())?.to_device(device)?;
    let test_x = Tensor::<f32>::stack(&test_images.iter().collect::<Vec<_>>(), 0)?.to_device(device)?;
    let test_y = one_hot(&test_labels, class_names.len())?.to_device(device)?;
    println!("Training on {} images ({} augmented examples); testing on {} images",train_labels.len() / 2,train_labels.len(),test_labels.len());
    println!("Using device: {device}");
    let mut model = NeuralNetwork::<f32>::new_on(device);
    model.add_conv2d(3, 16, (3, 3), (1, 1), (1, 1))?;
    model.add_max_pool2d((2, 2), (2, 2), (0, 0))?;
    model.add_conv2d(16, 32, (3, 3), (1, 1), (1, 1))?;
    model.add_max_pool2d((2, 2), (2, 2), (0, 0))?;
    model.add_global_avg_pool2d()?;
    model.add_flatten()?;
    let mut model_rng = Rng::seed(7);
    model.emplace_dense(32,class_names.len(),Activation::None,Initializer::XavierUniform,&mut model_rng)?;
    println!("CNN has {} trainable parameters", model.param_count());
    let mut optimizer = Optimizer::adam(1e-3_f32)?;
    let options = FitOptions {epochs,batch_size,shuffle: true,seed: 42};
    for metrics in model.fit(&train_x,&train_y,Loss::CategoricalCrossEntropyWithLogits,&mut optimizer,&options)? { 
        println!("epoch {:>3}: loss {:.5}", metrics.epoch, metrics.loss);
    }
    let test_loss = model.eval(&test_x, &test_y, Loss::CategoricalCrossEntropyWithLogits)?;
    let accuracy = model.accuracy(&test_x, &test_y)?;
    println!("Test loss: {:.5}", test_loss);
    println!("Test accuracy: {:.2}%", accuracy * 100.0);

    let predictions = model.predict_classes(&test_x)?.to_vec()?;
    println!("Test predictions:");
    for (index, (expected, predicted)) in test_labels.iter().zip(predictions).enumerate() { println!("  image {:>4}: predicted={} actual={}",index + 1,class_names[predicted as usize],class_names[*expected]); }
    Ok(())
}

fn parse_arg(args: &[String], index: usize, default: usize, name: &str) -> Result<usize, Box<dyn Error>> {
    match args.get(index) {
        Some(value) => Ok(value.parse().map_err(|_| format!("invalid {name}: {value}"))?),
        None => Ok(default),
    }
}

fn one_hot(labels: &[usize], classes: usize) -> Result<Tensor<f32>, Box<dyn Error>> {
    let mut values = vec![0.0_f32; labels.len() * classes];
    for (row, &class_id) in labels.iter().enumerate() {
        values[row * classes + class_id] = 1.0;
    }
    Ok(Tensor::from_vec(values, &[labels.len(), classes])?)
}
