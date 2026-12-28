"""Bundle only reviewed definitions from the committed teammate notebook."""
import ast
import json
from pathlib import Path


def source():
    cells = json.loads(Path("mantis_ctf.ipynb").read_text())["cells"]
    definitions = []
    for i in (14,15):
        text = "".join(cells[i]["source"])
        node = ast.parse(text).body[0]
        assert node.name == ("channel_dropout" if i == 14 else "ResidualChannelMantis")
        definitions.append(ast.get_source_segment(text,node))
    chunks = [Path(p).read_text() for p in ("src/models/spectral.py","src/models/team.py")]
    return "\n".join(chunks + definitions + [Path("scripts/team_train.py").read_text()])


if __name__ == "__main__":
    folder = Path("kaggle/bearing-team-joint")
    folder.mkdir(parents=True,exist_ok=True)
    code = source()
    compile(code,"experiment.py","exec")
    (folder/"experiment.py").write_text(code)
    (folder/"kernel-metadata.json").write_text(json.dumps(dict(
        id="stepandem/bearing-team-joint",title="Bearing Team Joint",code_file="experiment.py",
        language="python",kernel_type="script",is_private=True,enable_gpu=True,enable_internet=False,
        dataset_sources=["stepandem/bearing-development-windows-512","stepandem/bearing-paired-holdouts",
                         "stepandem/bearing-team-plus"],competition_sources=[],kernel_sources=[]),indent=2))
