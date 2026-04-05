from setuptools import find_packages, setup

package_name = 'quad_mpc_constrained'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jeff',
    maintainer_email='jeff300fang@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'run_quad_constrained = quad_mpc_constrained.run_quad_constrained:main',
            'cmd_joints_repeater =  quad_mpc_constrained.cmd_joints_repeater:main',
            'mpc_plan_tracker = quad_mpc_constrained.mpc_plan_tracker:main'
        ],
    },
)
