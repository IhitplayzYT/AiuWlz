#[derive(Debug,Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Voting{
    Hard,
    Soft
}

#[derive(Debug,Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Sampling{
    Bagging,
    Pasting,
}

pub struct Configured;
pub struct Trained;