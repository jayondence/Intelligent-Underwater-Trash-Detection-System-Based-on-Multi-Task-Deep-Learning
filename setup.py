from setuptools import setup, find_packages

setup(
    name='mtl_underwater',
    version='0.1.0',
    description='Multi-task underwater debris detection and enhancement (skeleton)',
    packages=find_packages(exclude=('tests', 'configs')),
    install_requires=[
        'torch',
        'torchvision',
        'numpy',
        'opencv-python',
        'pyyaml',
    ],
    include_package_data=False,
)
