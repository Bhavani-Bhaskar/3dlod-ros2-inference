# from setuptools import find_packages, setup
# import os
# from glob import glob
# package_name = '3DLOD'

# setup(
#     name=package_name,
#     version='0.0.0',
#     packages=find_packages(exclude=['test']),
#     data_files=[
#         ('share/ament_index/resource_index/packages',
#             ['resource/' + package_name]),
#         ('share/' + package_name, ['package.xml']),

#         (
#             os.path.join(
#                 'share',
#                 package_name,
#                 'launch'
#             ),
#             glob('launch/*.launch.py')
#         ),
#     ],
#     install_requires=['setuptools'],
#     zip_safe=True,
#     maintainer='bhaskar',
#     maintainer_email='gandhambhaskar975@gmail.com',
#     description='TODO: Package description',
#     license='TODO: License declaration',
#     extras_require={
#         'test': [
#             'pytest',
#         ],
#     },
#     entry_points={
#         'console_scripts': [
#             'lidar_sub=3DLOD.lidar_sub:main',
#             'sensor_validator=3DLOD.sensor_validator:main'
#             'inference_node=3DLOD.inference_node:main'
#         ],
#     },
# )


from setuptools import setup
import os
from glob import glob
package_name = "3DLOD"
python_module = "three_d_lod"

setup(
    name=package_name,
    version="0.0.1",
    packages=[python_module],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        (
            os.path.join(
                'share',
                package_name,
                'launch'
            ),
            glob('launch/*.launch.py')
        ),
        (
            os.path.join('share', package_name, 'rviz'),
            glob('rviz/*.rviz')
        ),
        (
            os.path.join('share', package_name),
            ['README_GPU_INFERENCE.md']
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="bhaskar",
    maintainer_email="unset@example.com",
    description="PointPillars LiDAR detection ROS 2 package",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "inference_node = three_d_lod.inference_node:main",
            "hf_pointpillars_node = three_d_lod.hf_pointpillars_node:main",
            "hf_pointpillars_pedestrian_tree_node = "
            "three_d_lod.hf_pointpillars_pedestrian_tree_node:main",
        ],
    },
)
