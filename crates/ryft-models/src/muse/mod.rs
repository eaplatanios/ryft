//! Muse Glimmer 1.5 text decoder of the 30B release.
//!
//! Use [`MuseGlimmer1_5Configuration::new`] to describe the release and [`MuseGlimmer1_5Importer`] to read its decoder
//! parameters. For small examples without a checkpoint, pair [`MuseGlimmer1_5Configuration::reduced`] with
//! [`MuseGlimmer1_5Decoder::random`]. [`MuseGlimmer1_5Configuration::bind`] checks the parameter tree and returns a
//! [`MuseGlimmer1_5Model`] for training, scoring and incremental evaluation with a [`MuseGlimmer1_5Cache`].
//!
//! The release also holds a vision encoder, whose features callers insert into the embeddings that
//! [`MuseGlimmer1_5Model::hidden_states`] accepts. This module does not implement that encoder.

use crate::cache::KeyValueCache;

pub mod attention;
pub mod configuration;
pub mod decoder;
pub mod importer;

pub use configuration::MuseGlimmer1_5Configuration;
pub use decoder::{MuseGlimmer1_5Decoder, MuseGlimmer1_5Model};
pub use importer::{MuseGlimmer1_5Importer, export_muse_glimmer_1_5_decoder};

/// Key and value histories of a Muse Glimmer 1.5 decoder, one per layer. Local layers retain rings of recent positions
/// and global layers retain the whole prefix.
pub type MuseGlimmer1_5Cache<P> = KeyValueCache<P>;
