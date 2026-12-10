"""QIR-XTX research engineering candidate (Linux transfer scaffold).

This package is a *research engineering candidate*, not a product.  It does not
contain an implemented accelerator runtime:

  * every profile defaults to OFF;
  * the runtime state machine can never reach ACTIVE or
    ACTUAL_DISPATCH_VERIFIED in this build (there is no dispatch implementation);
  * product admission is PRODUCT_ADMISSION_NOT_ESTABLISHED.

Nothing in this package may be described as Linux GPU qualified.
"""

__version__ = "1.1.0"

PACKAGE_LABEL = "RESEARCH_ENGINEERING_CANDIDATE"
PRODUCT_ADMISSION = "PRODUCT_ADMISSION_NOT_ESTABLISHED"
