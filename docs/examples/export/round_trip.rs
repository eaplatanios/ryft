// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, ExecutableFunction, ExportError, ExportOptions,
    ExportedFunction, PlacementOptions, Session, StagedFunction,
};
use ryft::{
    Array, ArrayType, DataType, Dimension, DimensionBounds, DimensionVariable,
    Mul, Placeholder, ProgramError, Reduce, Shape,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh of one of its devices.
    let session = Session::new()?;
    let mesh = session.mesh([])?;

    // Stage `energy` for signals of 1 to 8 samples. Staging traces the
    // function into a program without compiling it.
    let length =
        DimensionVariable::new("length", DimensionBounds::new(1, Some(9))?);
    let signal_type = ArrayType::new(
        DataType::F32,
        Shape::new(vec![Dimension::Dynamic(length)]),
    );
    let staged = StagedFunction::<ArrayType, ArrayType>::stage(
        |_, _, samples| Ok(energy(samples)?),
        Vec::new(),
        signal_type,
        CompilationOptions::new(mesh.clone()),
    )?;

    // Export the staged function for the platform of this session and
    // print what the export records.
    let exported =
        session.export_staged_function(&staged, &ExportOptions::new())?;
    println!("platforms = {:?}", exported.platforms());
    println!("StableHLO version = {}", exported.stable_hlo_version());
    println!("{}", exported.to_stable_hlo()?);

    // Serialize the export to a file outside the project and read it back.
    let path = std::env::temp_dir()
        .join(format!("ryft-energy-{}.export", std::process::id()));
    std::fs::write(&path, exported.serialize()?)?;
    let bytes = std::fs::read(&path)?;
    std::fs::remove_file(&path)?;
    let restored = ExportedFunction::deserialize(&bytes)?;

    // Load the restored function, which compiles its module for the mesh.
    let loaded: ExecutableFunction<ArrayType, ArrayType> = session
        .load_exported_function(&restored, &mesh, &Placeholder, Placeholder)?;

    // Run the loaded function on signals of two different lengths.
    for (samples, expected) in
        [(vec![-2.0f32, 0.0, 3.0], 13.0), (vec![1.0, 2.0, 2.0, 0.0, 0.0], 9.0)]
    {
        let input = Array::vector(samples.clone())?;
        let input = session.place(input, PlacementOptions::default())?;
        let output = loaded.execute(&session, input)?;
        let output = output.copy_to_host()?.elements::<f32>()?;
        println!("energy of {samples:?} = {output:?}");
        assert_eq!(output, vec![expected]);
    }

    // Export for CUDA alone and try to load the result on this session.
    let options = ExportOptions::new().with_platforms(["cuda"]);
    let exported = session.export_staged_function(&staged, &options)?;
    match session.load_exported_function::<ArrayType, ArrayType>(
        &exported,
        &mesh,
        &Placeholder,
        Placeholder,
    ) {
        Err(Error::Export(error @ ExportError::UnsupportedPlatform { .. })) => {
            println!("{error}")
        }
        Err(error) => return Err(error),
        Ok(_) => println!("loaded on {}", session.target()?.platform_name()),
    }

    Ok(())
}
// ANCHOR_END: main
