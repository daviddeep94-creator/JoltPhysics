"""Build/run the native muscle test, never touching Unity plugin binaries."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--zig", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--debug-renderer", action="store_true", help="Compile with JPH_DEBUG_RENDERER; must match any supplied archive")
parser.add_argument("--static-library", type=Path, help="Link an existing matching static archive instead of compiling Jolt sources")
parser.add_argument("--c-abi", action="store_true", help="Compile the C11 ABI test and current joltc implementation")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
native = root.parents[1]
out = Path(args.output).resolve()
if not out.parent.is_dir():
    parser.error("Output parent must already exist")
# Reuse the production source manifest; C ABI mode compiles current joltc separately.
manifest = (native / "build.zig").read_text(encoding="utf-8-sig")
sources = re.findall(r'jolt_dir \+\+ "([^"]+\.cpp)"', manifest)
if not sources or len(sources) != len(set(sources)):
    parser.error("Invalid or duplicate Jolt source manifest")
command = [args.zig, "c++", "-std=c++17", "-O0", "-g", "-fdeclspec",
           "-fexceptions", "-DJPH_ENABLE_ASSERTS", "-DJPH_CROSS_PLATFORM_DETERMINISTIC",
           "-I", str(root)]
if args.debug_renderer:
    command.append("-DJPH_DEBUG_RENDERER")
if args.c_abi:
    c_object = out.with_suffix(".c.obj")
    c_command = [args.zig, "cc", "-std=c11", "-O0", "-g", "-fdeclspec",
                 "-I", str(native / "lib/joltc"), "-c",
                 str(Path(__file__).resolve().with_name("MuscleTreeCAbi.c")), "-o", str(c_object)]
    print("Compiling genuine C11 client against public joltc.h", flush=True)
    c_result = subprocess.run(c_command, cwd=root)
    if c_result.returncode:
        sys.exit(c_result.returncode)
    command.extend([str(c_object), str(native / "lib/joltc/joltc.cpp"),
                    str(native / "lib/joltc/joltc_assert.cpp")])
else:
    command.append(str(Path(__file__).resolve().with_name("MuscleTreeConstraintIntegration.cpp")))
if args.static_library:
    archive = args.static_library.resolve()
    if not archive.is_file():
        parser.error("Static library must exist")
    if args.c_abi:
        # COFF dllexport directives force the archive's old ABI object into the link.
        # Strip only these exact members from a COPY, never alter the source archive.
        members = subprocess.check_output([args.zig, "ar", "t", str(archive)], text=True).splitlines()
        old_abi = [m for m in members if m.replace("\\", "/").rsplit("/", 1)[-1] in ("joltc.obj", "joltc_assert.obj")]
        if len(old_abi) != 2:
            parser.error("Expected exactly two old C ABI members in production archive")
        isolated_archive = out.with_suffix(".jolt-only.lib")
        shutil.copyfile(archive, isolated_archive)
        stripped = subprocess.run([args.zig, "ar", "d", str(isolated_archive), *old_abi])
        if stripped.returncode:
            sys.exit(stripped.returncode)
        remaining = subprocess.check_output([args.zig, "ar", "t", str(isolated_archive)], text=True).splitlines()
        if len(remaining) != len(members) - 2 or any(m in remaining for m in old_abi):
            parser.error("Old ABI members were not removed from isolated archive")
        archive = isolated_archive
    command.append(str(archive))
    print(f"Linking integration test against static archive: {archive}", flush=True)
else:
    command.extend(str(root / source) for source in sources)
    print(f"Building integration executable from {len(sources)} Jolt translation units", flush=True)
command.extend(["-o", str(out)])
compiled = subprocess.run(command, cwd=root)
if compiled.returncode:
    sys.exit(compiled.returncode)
print("Full Jolt link succeeded; running integration tests", flush=True)
sys.exit(subprocess.run([str(out)], cwd=out.parent).returncode)
