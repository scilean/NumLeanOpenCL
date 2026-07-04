import NumLeanOpenCL.Tests.Float32Vector

def main : IO Unit := do
  let _ ← NumLean.initOpenCLContext
  NumLeanOpenCL.Tests.Float32Vector.run
  IO.println "OpenCLFloat32Vector tests passed"
