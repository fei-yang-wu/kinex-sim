from setuptools import find_packages, setup

package = "kinex_sim_vega_wuji"

setup(
    name=package,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "kinex_sim.backends": ["vega_wuji = kinex_sim_vega_wuji.backend:VegaWujiWorker"],
    },
)
