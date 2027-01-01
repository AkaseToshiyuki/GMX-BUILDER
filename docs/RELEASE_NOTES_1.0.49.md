# GMXBUILDER 1.0.49

[简体中文](RELEASE_NOTES_1.0.49.zh-CN.md)

The application and installer require Python 3.13 or newer. CI runs on Python 3.13.

Upgrade older Python interpreters before recreating the project environment. The separate AmberTools and GAFF2 toolchain retains its existing versions.

If `python3` is older than 3.13, run `PYTHON_BIN=python3.13 ./install-local.sh` to select the interpreter.
