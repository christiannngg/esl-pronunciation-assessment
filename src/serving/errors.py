from __future__ import annotations


class AssessmentError(Exception):
    status_code = 500
    code = "assessment_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnknownPromptError(AssessmentError):
    status_code = 404
    code = "unknown_prompt"


class AudioError(AssessmentError):
    status_code = 422
    code = "invalid_audio"


class AlignmentError(AssessmentError):
    status_code = 422
    code = "alignment_failed"


class UploadTooLargeError(AssessmentError):
    status_code = 413
    code = "upload_too_large"


class ConfigurationError(AssessmentError):
    status_code = 500
    code = "server_misconfigured"


class ScoringError(AssessmentError):
    status_code = 500
    code = "scoring_failed"


class CompareUnavailableError(AssessmentError):
    status_code = 400
    code = "compare_unavailable"
