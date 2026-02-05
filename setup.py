import os
import subprocess
import sys
from setuptools import setup, find_packages
from setuptools.command.install import install as _install
from setuptools.command.develop import develop as _develop


def install_pointops():
    """Install the 'pointops' submodule (editable) unless explicitly skipped."""
    if os.environ.get("TRANSLOC4D_SKIP_POINTOPS", "0") == "1":
        return

    setup_dir = os.path.dirname(os.path.abspath(__file__))
    pointops_path = os.path.join(setup_dir, "pointops")

    if os.path.exists(pointops_path):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", pointops_path])
    else:
        raise FileNotFoundError("Couldn't find pointops setup.py at {}".format(pointops_path))


class InstallWithPointops(_install):
    def run(self):
        super().run()
        install_pointops()


class DevelopWithPointops(_develop):
    def run(self):
        super().run()
        install_pointops()


setup(
    name="transloc4d",
    version="0.1",
    packages=find_packages(),
    install_requires=[],
    cmdclass={
        "install": InstallWithPointops,
        "develop": DevelopWithPointops,
    },
)
