import NumLeanOpenCL.Tests.Float32Vector

def main : IO Unit := do
  NumLeanOpenCL.Tests.Float32Vector.run
  IO.println "OpenCLFloat32Vector tests passed"
