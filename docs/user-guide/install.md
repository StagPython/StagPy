Installation
============

StagPy is available on the [Python Package
Index](https://pypi.org/project/stagpy/).

You can use [uv to manage Python environments](https://docs.astral.sh/uv/).

Installation as a CLI tool
--------------------------

If you are interested in using the `stagpy` command line interface,
you can install it as a tool with uv:

```sh title="shell"
uv tool install stagpy
```

This installs `stagpy` in its own environment, isolated from other packages to
avoid conflicts.

You can then update StagPy with the following command:

```sh title="shell"
uv tool upgrade stagpy
```

[More information about uv tools](https://docs.astral.sh/uv/concepts/tools/).

Installation in a uv managed environment
----------------------------------------

A convenient way to use StagPy in script is by leveraging uv environments.

For a fully-fledged project, you can add StagPy as a dependency
to your `pyproject.toml` with
```sh title="shell"
uv add stagpy
```

For a standalone script, say `script.py`, you can leverage [PEP723
metadata](https://peps.python.org/pep-0723/):
```sh title="shell"
uv add stagpy --script=script.py
uv run --script script.py  # uv will automatically resolve dependencies
```

For convenience, you can add the following shebang to your script:
```py title="script.py"
#!/usr/bin/env -S uv run --script
```


Shell completions
-----------------

You can enable command-line auto-completion if you use either bash or zsh.

For bash:

```sh title="shell"
# adapt path as appropriate for your system
mkdir -p ~/.local/share/bash-completion/completions
cd !$
stagpy completions --bash
```

For zsh, with `fpath+=~/.zfunc` in your `.zshrc`:

```sh title="shell"
cd ~/.zfunc
stagpy completions --zsh
```

Enjoy!
