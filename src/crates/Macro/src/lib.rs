use proc_macro::TokenStream;
use proc_macro2::Span;
use syn::{Block, Ident, Pat, Stmt, parse_macro_input};
use Tensors::autograd;


#[proc_macro]
pub fn with_grad(input: TokenStream) -> TokenStream{
    let parsed = parse_macro_input!(input as Block);
    quote::quote! {
        autograd::with_grad( || #parsed)
    }.into()
}

macro_rules! If {
    ($expr:expr,$a:expr,$b:expr) => {
        if $expr{
            $a
        }else{
            $b
        }
    };
    ($t1:ty,$t2:ty) => {
        if $t1 == $t2 {
            true
        }else{
            false
        }
    }
}


macro_rules! impl_checkpointable {
    ($model:ty, [$($field:ident),* $(,)?]) => {

        impl Serialisable for $model {
            fn serialise(
                &self,
                schema: &[&str],
            ) -> serde_json::Result<String> {

                let mut map = serde_json::Map::new();

                for &field in schema {
                    match field {
                        $(
                            stringify!($field) => {
                                map.insert(
                                    field.to_string(),
                                    serde_json::to_value(&self.$field)?
                                );
                            }
                        )*

                        _ => {
                            return Err(
                                <serde_json::Error as serde::ser::Error>::custom(
                                    format!("Unknown field: {field}")
                                )
                            );
                        }
                    }
                }

                serde_json::to_string(&map)
            }
        }

        impl Deserialisable for $model {
            fn deserialise(
                &mut self,
                serialised: &str,
                schema: &[&str],
            ) -> serde_json::Result<()> {

                let mut map: serde_json::Map<String, serde_json::Value> =
                    serde_json::from_str(serialised)?;

                for &field in schema {
                    match field {
                        $(
                            stringify!($field) => {
                                let value = map.remove(field).ok_or_else(|| {
                                    <serde_json::Error as serde::de::Error>::custom(
                                        format!("Missing field: {field}")
                                    )
                                })?;

                                self.$field = serde_json::from_value(value)?;
                            }
                        )*

                        _ => {
                            return Err(
                                <serde_json::Error as serde::de::Error>::custom(
                                    format!("Unknown field: {field}")
                                )
                            );
                        }
                    }
                }

                Ok(())
            }
        }
    };
}

// #[proc_macro]
// pub fn autograd(input: TokenStream) -> TokenStream{
//     let parsed = parse_macro_input!(input as Block);
//     let mut ret:TokenStream = quote::quote! {
//         autograd::with_grad( || #parsed)
//     }.into();
// 
//     let last_var = parsed.stmts.iter().rev().find_map(|x|{
//         if let Stmt::Local(last) = x{
//             if let Pat::Ident(ident) = &last.pat {
//                 return Some(ident.ident.to_string());
//             }
//         }
//         None
//     });
//     
//     if let Some(last_varib) = last_var{
//         let last_varib = Ident::new(&last_varib, Span::call_site());
//         ret.extend(quote::quote! {
//             #last_varib.backward();
//         });
//         ret
//     }else{
//         ret
//     }
// 
// }


