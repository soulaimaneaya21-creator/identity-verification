from importlib.metadata import PackageNotFoundError, version


def test_required_runtime_packages_are_installed():
    for package in ("numpy", "opencv-python", "pytest"):
        try:
            installed_version = version(package)
        except PackageNotFoundError:
            installed_version = None
        assert installed_version
