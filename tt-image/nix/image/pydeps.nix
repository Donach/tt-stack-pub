# The two pure-Python build helpers setup.py imports that the dev base does not ship (no pip, no
# wheel, no setuptools_scm in /opt/venv). In the Dockerfile `pip wheel` fetched them into an
# isolated env; offline, they are pinned wheels from PyPI, unpacked for PYTHONPATH.
# setuptools 80.10.2 (pyproject's pin), packaging, tomli and typing_extensions are already in the
# base venv.
{ lib, fetchurl, runCommand, unzip }:
let
  wheels = [
    (fetchurl {
      url = "https://files.pythonhosted.org/packages/a0/b9/1906bfeb30f2fc13bb39bf7ddb8749784c05faadbd18a21cf141ba37bff2/setuptools_scm-8.1.0-py3-none-any.whl";
      name = "setuptools_scm-8.1.0-py3-none-any.whl";
      sha256 = "897a3226a6fd4a6eb2f068745e49733261a21f70b1bb28fce0339feb978d9af3";
    })
    (fetchurl {
      url = "https://files.pythonhosted.org/packages/0b/2c/87f3254fd8ffd29e4c02732eee68a83a1d3c346ae39bc6822dcbcb697f2b/wheel-0.45.1-py3-none-any.whl";
      name = "wheel-0.45.1-py3-none-any.whl";
      sha256 = "708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248";
    })
  ];
in
runCommand "tt-image-pydeps" { nativeBuildInputs = [ unzip ]; } ''
  mkdir $out
  ${lib.concatMapStringsSep "\n" (w: "unzip -q ${w} -d $out") wheels}
''
