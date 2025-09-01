from setuptools import setup, find_packages

setup(
    name="nba-ml",
    version="1.0.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=open("requirements.txt").read().splitlines(),
)