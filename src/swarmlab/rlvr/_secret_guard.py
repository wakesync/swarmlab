"""Compatibility exports for the shared harness and RLVR credential guard."""

from swarmlab.contracts.secret_guard import (
    REDACTED as REDACTED,
)
from swarmlab.contracts.secret_guard import (
    KeyClass as KeyClass,
)
from swarmlab.contracts.secret_guard import (
    classify_credential_key as classify_credential_key,
)
from swarmlab.contracts.secret_guard import (
    credential_key as credential_key,
)
from swarmlab.contracts.secret_guard import (
    detect_credential as detect_credential,
)
from swarmlab.contracts.secret_guard import (
    detect_in_object as detect_in_object,
)
from swarmlab.contracts.secret_guard import (
    normalize_for_detection as normalize_for_detection,
)
from swarmlab.contracts.secret_guard import (
    refuse_symlinks_in_path as refuse_symlinks_in_path,
)
from swarmlab.harness._secret_guard import (
    load_secrets_from_files as load_secrets_from_files,
)
from swarmlab.harness._secret_guard import (
    redact_context_field as redact_context_field,
)
from swarmlab.harness._secret_guard import (
    redact_secrets as redact_secrets,
)
from swarmlab.harness._secret_guard import (
    split_and_redact_prompt as split_and_redact_prompt,
)
