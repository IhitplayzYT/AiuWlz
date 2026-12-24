use std::fs;
pub mod Contracts{
    
    pub trait Serialisable{
        fn serialise(&self,schema:&[&str]) -> serde_json::Result<String>;
    }

    pub trait Deserialisable{
        fn deserialise(&mut self,serialised:&str,schema:&[&str]) -> serde_json::Result<()>;
    }

    pub trait Checkpointable: Serialisable + Deserialisable {
        fn save(&self,path:&str) -> Result<(),CheckpointError>;
        fn load(&mut self,path:&str) -> Result<(),CheckpointError>;
    }

    fn x() {
    }

    pub struct CheckpointModel<T>{
        base_model: T,
    }

    impl<T> Serialisable for CheckpointModel<T> {
        fn serialise(&self,schema:&[&str]) -> serde_json::Result<String> {
            todo!()
        }
    }

    impl<T> Deserialisable for CheckpointModel<T> {
        fn deserialise(&mut self,serialised:&str,schema:&[&str]) -> serde_json::Result<()> {
            todo!()
        }
    }

    impl<T> Checkpointable for CheckpointModel<T> {
        fn load(&self,path:&str) -> Result<(),std::io::Error> {
           Ok(()) 
        }

        fn save(&self,path:&str) -> Result<(),std::io::Error> {
            
            Ok(())    
        }


    }

    pub enum CheckpointError {
        Io(std::io::Error),
        Serde(serde_json::Error)
    }

    impl From<std::io::Error> for CheckpointError {
        fn from(err: std::io::Error) -> Self {
            Self::Io(err)
        }
    }

    impl From<serde_json::Error> for CheckpointError {
        fn from(err: serde_json::Error) -> Self {
            Self::Serde(err)
        }
    }


    macro_rules! impl_checkpointable {
        ($model:ty, [$($field:ident),* $(,)?]) => {

            impl Serialisable for $model {
                fn serialise(&self,schema: &[&str]) -> serde_json::Result<String> {
                    let mut map = serde_json::Map::new();
                    for &field in schema {
                        match field {
                            $(stringify!($field) => {map.insert(field.to_string(),serde_json::to_value(&self.$field)?);})*
                            _ => { return Err(<serde_json::Error as serde::ser::Error>::custom(format!("Unknown field: {field}"))); }
                        }
                    }
                    serde_json::to_string(&map)
                }
            }

            impl Deserialisable for $model {
                fn deserialise(&mut self,serialised: &str,schema: &[&str],) -> serde_json::Result<()> {
                    let mut map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(serialised)?;
                    for &field in schema {
                        match field {
                            $(stringify!($field) => {
                                    let value = map.remove(field).ok_or_else(|| {<serde_json::Error as serde::de::Error>::custom(format!("Missing field: {field}"))})?;
                                    self.$field = serde_json::from_value(value)?;
                                })*
                            _ => {return Err(<serde_json::Error as serde::de::Error>::custom(format!("Unknown field: {field}")));}
                        }
                    }
                    Ok(())
                }
            }

            impl Checkpointable for $model {
                fn save(&self, path: &str) -> Result<(), CheckpointError> {
                    std::fs::write(path, self.serialise()?)?;
                    Ok(())
                }

                fn load(&mut self, path: &str) -> Result<(), CheckpointError> {
                    let data = std::fs::read_to_string(path)?;
                    self.deserialise(&data)?;
                    Ok(())
                }
            }
        }
    }

pub(crate) use impl_checkpointable;
}