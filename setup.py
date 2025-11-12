# setup.py
from setuptools import setup, find_packages

setup(
    name="multitask-underwater-detection",
    version="1.0.0",
    description="Multi-task learning framework for underwater garbage detection and enhancement",
    author="Your Team",
    packages=find_packages(include=['configs', 'data', 'engines', 'losses', 'models', 'scripts', 'utils']),
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0", 
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "PyYAML>=6.0",
        "matplotlib>=3.5.0",
        "tqdm>=4.64.0",
    ],
    python_requires=">=3.8",
    entry_points={
        'console_scripts': [
            'multitask-train=scripts.train_improved:main',
            'multitask-eval=scripts.evaluate_unified:main', 
            'multitask-exp=scripts.experiment_manager:main',
        ],
    },
    include_package_data=True,
)