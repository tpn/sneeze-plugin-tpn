"""Reviewed execution-profile allowlist.

This registry is intentionally separate from the attested OCR implementation
bundle. Qualified profiles bind that implementation digest, so including
their hashes in the implementation digest would create a circular identity:
the profile would depend on a digest that itself depended on the profile.

Adding an entry remains a source-controlled review decision. The attested
validation and selection logic lives in :mod:`sneeze.tpn.ocr_profiles`.
"""

from __future__ import annotations

TRUSTED_QUALIFIED_PROFILE_SHA256S: frozenset[str] = frozenset(
    {
        "5bfa4397226d58458b3427f2964aa42d2ac7e8239c6f92a30cb2a822366bbf7d",
        "a6cc85d1860e3e73365da87175468c285f6279dbd991d25a8637180a15be1737",
    }
)


__all__ = ["TRUSTED_QUALIFIED_PROFILE_SHA256S"]
