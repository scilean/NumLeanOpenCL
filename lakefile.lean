import Lake
open System Lake DSL

package NumLeanOpenCL where
  version := v!"0.1.0"
  leanOptions := #[
    ⟨`backward.do.legacy, false⟩
  ]

require NumLean from git "git@github.com:scilean/NumLean.git" @ "2be7e9cdfd887a811f348a308843fb7e91cf9792"

/-- NumLean's native library (built in `.lake/packages/NumLean`), needed by executables that use NumLean's externs. -/
def numLeanNativeLinkArgs : Array String :=
  let dir := (__dir__ / ".lake" / "packages" / "NumLean" / ".lake" / "build" / "lib").toString
  #[s!"-L{dir}", "-lNumLeanNative", s!"-Wl,-rpath,{dir}"]

/-- The OpenCL runtime and kernels: every `c/*.c`, linked against the system `libOpenCL`. -/
target libNumLeanOpenCLNative pkg : Dynlib := do
  let entries ← (pkg.dir / "c").readDir
  let cFiles := entries.filterMap fun e =>
    if e.path.extension == some "c" then some e.path else none
  let objJobs ← cFiles.mapM fun cFile => do
    let srcJob ← inputFile cFile true
    let oFile := (pkg.buildDir / "c" / cFile.fileName.get!).withExtension "o"
    buildO oFile srcJob #["-I", (← getLeanIncludeDir).toString]
      #["-fPIC", "-O2", "-ffp-contract=off"] "cc" getLeanTrace
  buildSharedLib "NumLeanOpenCLNative" (pkg.sharedLibDir / nameToSharedLib "NumLeanOpenCLNative")
    objJobs #[] #["-lOpenCL"] #[] "cc" getLeanTrace

@[default_target]
lean_lib NumLeanOpenCL where

/-- Modules with `@[extern]` functions are precompiled so that `#eval` can call them. -/
lean_lib NumLeanOpenCL.Runtime where
  precompileModules := true
  moreLinkLibs := #[libNumLeanOpenCLNative]

/-- The test modules. Not `Tests.*`: NumLean has `Tests` libraries, which capture that prefix. -/
lean_lib OpenCLTests where
  srcDir := "Tests"

@[test_driver]
lean_exe tests where
  root := `Tests
  moreLinkLibs := #[libNumLeanOpenCLNative]
  moreLinkArgs := numLeanNativeLinkArgs
