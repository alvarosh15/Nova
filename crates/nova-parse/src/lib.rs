//! PDF 1.7 (ISO 32000-1) document parser: lexer, object model, classic & stream XRef,
//! object streams, lazy iterative page tree, and resource inheritance.
//!
//! Entry point: [`PdfDoc::open`] / [`PdfDoc::from_bytes`]. Stream filters are supplied by the
//! caller through the [`StreamDecoder`] trait, so this crate never depends on codec details.

#![forbid(unsafe_code)]

pub use nova_core::{Budget, NovaError, NovaResult};

mod cache;
mod crypt;
pub mod decode;
pub mod doc;
pub mod lexer;
mod loader;
pub mod object;
pub mod pages;
mod repair;
pub mod source;
pub mod xref;

#[cfg(test)]
mod tests;

pub use decode::{NoopDecoder, StreamDecoder};
pub use doc::PdfDoc;
pub use lexer::{Lexer, RefMode, Token, parse_object, parse_object_from};
pub use object::{ObjRef, PdfDict, PdfObj, PdfStream};
pub use pages::PageInfo;
pub use source::{PdfSource, StreamReader};
