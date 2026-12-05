"""Keep the default test run to the tests it can serve.

verification/cf_proposal holds the tests of the CF grid mapping reader. They are scripts with
their own entry points, and they need cfdm and xarray, which the default job does not install.
The cf-reader job in .github/workflows/ci.yml is set up to run them, so they are left out of
collection here.
"""
collect_ignore = ["verification/cf_proposal"]
