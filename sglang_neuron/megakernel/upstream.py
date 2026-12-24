# SPDX-License-Identifier: Apache-2.0
"""The one module of the megakernel host that imports SGLang's megakernel contract
(``sglang.kernels.plugin_kernels.megakernel.spec``).

The contract is SGLang's: ``MegakernelSpec`` (requirements, numerics, ``max_rows``, ``build``),
``BuildContext``, ``Step`` and the ``BuiltMegakernel`` protocol (``widths``, ``summary``, ``plan``, ``forward`` and the
optional draft entries). The host adds nothing to the structs; a Neuron step is a ``Step`` subclass
(``built.NeuronStep``). A tree without the contract, or with another API version, refuses here with the reason.
"""
from __future__ import annotations

from functools import cache
from types import ModuleType, SimpleNamespace
from typing import Any, Optional

try:
    from sglang.kernels.plugin_kernels.megakernel import spec as _spec
except Exception as _err:  # noqa: BLE001 -- a tree older than the contract; refused at use
    _spec = None
    _IMPORT_ERROR: Optional[BaseException] = _err
else:
    _IMPORT_ERROR = None

# API v3 is used by the current image pin. API v6 is used by the upstream stack.
SUPPORTED_API_VERSIONS = (3, 6)
# The SGLang flag under which SGLang's binding installs a megakernel (the platform seams route it to this host).
FLAG = "--enable-nvidia-megakernel" if getattr(_spec, "MEGAKERNEL_API_VERSION", None) == 3 else "--enable-megakernel"


def available() -> bool:
    """Whether the served SGLang tree carries the megakernel contract at the version the host is written against."""
    return _spec is not None and getattr(_spec, "MEGAKERNEL_API_VERSION", None) in SUPPORTED_API_VERSIONS


def unavailable_reason() -> str:
    if _spec is None:
        return (f"the served SGLang tree has no megakernel contract (sglang.kernels.plugin_kernels.megakernel.spec does not "
                f"import: {_IMPORT_ERROR!r})")
    return (f"the served SGLang tree's megakernel contract is API version {_spec.MEGAKERNEL_API_VERSION}; the host is "
            f"written against one of {SUPPORTED_API_VERSIONS}")


def require() -> Any:
    """The contract module, or a refusal naming why this tree cannot serve a megakernel."""
    if not available():
        raise RuntimeError(unavailable_reason())
    return _spec


@cache
def lifecycle() -> ModuleType | SimpleNamespace:
    """Expose the v6 accessor names on both the pinned image and the upstream stack."""
    if require().MEGAKERNEL_API_VERSION == 3:
        from sglang.srt.kernel_plugins import megakernel

        return SimpleNamespace(
            built_megakernel=megakernel.oot_built_megakernel,
            megakernel_dispatch=megakernel.oot_megakernel_dispatch,
            megakernel_pool_layout=megakernel.oot_megakernel_pool_layout,
        )

    from sglang.srt.kernel_plugins.megakernel import lifecycle as module

    return module
