//! Gemma 4 text and multimodal models, including the 12B Unified and 26B-A4B variants.
//!
//! Use [`Gemma4Configuration::new`] to describe a release and [`Gemma4Importer`] to read its parameters. For small
//! examples without a checkpoint, pair [`Gemma4Configuration::reduced`] with [`Gemma4Decoder::random`].
//! [`Gemma4Configuration::bind`] checks the parameter tree and returns a [`Gemma4Model`] for training, scoring and
//! incremental evaluation with a [`Gemma4Cache`]. A tied embedding has a single owner in this tree.
//!
//! Use [`Gemma4Media::pack`] to prepare image and audio spans and [`Gemma4Model::hidden_states`] to process embedded
//! inputs. Each [`Gemma4Assistant`] reads the corresponding target model's cache without writing to it.

use crate::cache::KeyValueCache;

pub mod assistant;
pub mod attention;
pub mod audio;
pub mod configuration;
pub mod decoder;
pub mod importer;
pub mod media;
mod projections;
pub mod vision;

pub use assistant::Gemma4Assistant;
pub use audio::{Gemma4Audio, Gemma4AudioEncoder};
pub use configuration::{Gemma4Configuration, Gemma4Variant};
pub use decoder::{Gemma4Decoder, Gemma4Model, Gemma4Training};
pub use importer::{Gemma4Importer, export_gemma_4_decoder};
pub use media::Gemma4Media;
pub use vision::{Gemma4Image, Gemma4VisionEncoder};

/// Key and value histories of a Gemma 4 decoder. Local layers retain rings of recent positions and global layers retain
/// the whole prefix. A layer that reuses keys and values reads its producer's history without allocating its own.
pub type Gemma4Cache<P> = KeyValueCache<P>;
