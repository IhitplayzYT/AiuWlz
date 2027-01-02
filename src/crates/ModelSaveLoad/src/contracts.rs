use std::fs;
pub mod Contracts{
    
    pub trait Serialisable{
        /// Serialise the complete when schema is empty, or else named fields in schema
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

    #[derive(serde::Serialize, serde::Deserialize)]
    pub struct CheckpointModel<T>{
        base_model: T,
    }

    impl<T> CheckpointModel<T> {
        pub fn new(base_model: T) -> Self { Self { base_model } }
        pub fn model(&self) -> &T { &self.base_model }
        pub fn model_mut(&mut self) -> &mut T { &mut self.base_model }
        pub fn into_inner(self) -> T { self.base_model }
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


    impl<T> Serialisable for T where T: serde::Serialize {
        fn serialise(&self, schema: &[&str]) -> serde_json::Result<String> {
            let value = serde_json::to_value(self)?;
            if schema.is_empty() { return serde_json::to_string(&value); }
            let object = value.as_object().ok_or_else(|| <serde_json::Error as serde::ser::Error>::custom("schema selection requires a JSON object"))?;
            let mut selected = serde_json::Map::new();
            for &field in schema {
                let value = object.get(field).ok_or_else(|| <serde_json::Error as serde::ser::Error>::custom(format!("Unknown field: {field}")))?;
                selected.insert(field.to_string(), value.clone());
            }
            serde_json::to_string(&selected)
        }
    }

    impl<T> Deserialisable for T where T: serde::Serialize + serde::de::DeserializeOwned {
        fn deserialise(&mut self, serialised: &str, schema: &[&str]) -> serde_json::Result<()> {
            let incoming: serde_json::Value = serde_json::from_str(serialised)?;
            if schema.is_empty() {
                *self = serde_json::from_value(incoming)?;
                return Ok(());
            }
            let incoming = incoming.as_object().ok_or_else(|| <serde_json::Error as serde::de::Error>::custom("schema selection requires a JSON object"))?;
            let mut merged = serde_json::to_value(&*self)?;
            let target = merged.as_object_mut().ok_or_else(|| <serde_json::Error as serde::de::Error>::custom("schema selection requires a JSON object"))?;
            for &field in schema {
                let value = incoming.get(field).ok_or_else(|| <serde_json::Error as serde::de::Error>::custom(format!("Missing field: {field}")))?;
                if !target.contains_key(field) { return Err(<serde_json::Error as serde::de::Error>::custom(format!("Unknown field: {field}"))); }
                target.insert(field.to_string(), value.clone());
            }
            *self = serde_json::from_value(merged)?;
            Ok(())
        }
    }

    impl<T> Checkpointable for T where T: serde::Serialize + serde::de::DeserializeOwned {
        fn save(&self, path: &str) -> Result<(), CheckpointError> {
            std::fs::write(path, self.serialise(&[])?)?;
            Ok(())
        }
        fn load(&mut self, path: &str) -> Result<(), CheckpointError> {
            let data = std::fs::read_to_string(path)?;
            self.deserialise(&data, &[])?;
            Ok(())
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
                    std::fs::write(path, self.serialise(&[$(stringify!($field)),*])?)?;
                    Ok(())
                }

                fn load(&mut self, path: &str) -> Result<(), CheckpointError> {
                    let data = std::fs::read_to_string(path)?;
                    self.deserialise(&data, &[$(stringify!($field)),*])?;
                    Ok(())
                }
            }
        }
    }

pub(crate) use impl_checkpointable;
}