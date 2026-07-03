from setuptools import setup

setup(
    name="xhat",
    version="0.1.0",
    description="Drift residual for long-context agents — measures warrant, not tokens.",
    license="Apache-2.0",
    py_modules=["xhat"],
    python_requires=">=3.8",
    entry_points={"console_scripts": ["xhat=xhat:main"]},
)
