package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.DirectionEvidence
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.ThemeMode

internal val Stage.titleRes get() = when (this) {
    Stage.Corners -> R.string.stage_corners
    Stage.Perspective -> R.string.stage_perspective
    Stage.Orientation -> R.string.stage_orientation
    Stage.Prepare -> R.string.stage_prepare
    Stage.BoundaryValidation -> R.string.stage_boundary_validation
    Stage.ScreenRecovery -> R.string.stage_screen_recovery
    Stage.TextureRecovery -> R.string.stage_texture_recovery
    Stage.ClippedRecovery -> R.string.stage_clipped_recovery
    Stage.NeuralCorners -> R.string.stage_neural_corners
    Stage.CornerRefinement -> R.string.stage_corner_refinement
    Stage.AnalysisView -> R.string.stage_analysis_view
    Stage.TextEvidence -> R.string.stage_text_evidence
    Stage.LayoutEvidence -> R.string.stage_layout_evidence
    Stage.CharacterShape -> R.string.stage_character_shape
    Stage.OrientationDecision -> R.string.stage_orientation_decision
    Stage.OcrDirection -> R.string.stage_ocr_direction
}

internal val Stage.descriptionRes get() = when (this) {
    Stage.Corners -> R.string.stage_corners_desc
    Stage.Perspective -> R.string.stage_perspective_desc
    Stage.Orientation -> R.string.stage_orientation_desc
    Stage.Prepare -> R.string.stage_prepare_desc
    Stage.BoundaryValidation -> R.string.stage_boundary_validation_desc
    Stage.ScreenRecovery -> R.string.stage_screen_recovery_desc
    Stage.TextureRecovery -> R.string.stage_texture_recovery_desc
    Stage.ClippedRecovery -> R.string.stage_clipped_recovery_desc
    Stage.NeuralCorners -> R.string.stage_neural_corners_desc
    Stage.CornerRefinement -> R.string.stage_corner_refinement_desc
    Stage.AnalysisView -> R.string.stage_analysis_view_desc
    Stage.TextEvidence -> R.string.stage_text_evidence_desc
    Stage.LayoutEvidence -> R.string.stage_layout_evidence_desc
    Stage.CharacterShape -> R.string.stage_character_shape_desc
    Stage.OrientationDecision -> R.string.stage_orientation_decision_desc
    Stage.OcrDirection -> R.string.stage_ocr_direction_desc
}

internal val Stage.metricRes get() = when (this) {
    Stage.Orientation, Stage.OcrDirection -> R.string.metric_degrees
    Stage.OrientationDecision -> R.string.metric_percent
    Stage.TextEvidence, Stage.CharacterShape -> R.string.metric_glyphs
    Stage.LayoutEvidence -> R.string.metric_ratio
    else -> null
}

internal val Decision.textRes get() = when (this) {
    Decision.Applied -> R.string.decision_applied
    Decision.Preview -> R.string.decision_preview
    Decision.LinePreview -> R.string.corner_line_preview
    Decision.NoPage -> R.string.decision_no_page
    Decision.AmbiguousPage -> R.string.decision_ambiguous
    Decision.Upright -> R.string.decision_upright
    Decision.UncertainDirection -> R.string.decision_uncertain
    Decision.Manual -> R.string.decision_manual
    Decision.Skipped -> R.string.decision_skipped
    Decision.NoEvidence -> R.string.decision_no_evidence
    Decision.RejectedBoundary -> R.string.decision_boundary_rejected
    Decision.Evidence -> R.string.decision_evidence
    Decision.Fallback -> R.string.decision_fallback
    Decision.DefaultView -> R.string.decision_default_view
    Decision.Disabled -> R.string.decision_disabled
    Decision.Unavailable -> R.string.decision_unavailable
    Decision.Rules -> R.string.decision_rules
    Decision.Crop -> R.string.decision_crop
    Decision.A4 -> R.string.decision_a4
}

internal val Problem.textRes get() = when (this) {
    Problem.Photo -> R.string.error_photo
    Problem.Storage -> R.string.error_storage
    Problem.Processing -> R.string.error_processing
    Problem.Offline -> R.string.error_offline
    Problem.Configuration -> R.string.error_configuration
    Problem.Authentication -> R.string.error_auth
    Problem.RateLimit -> R.string.error_rate
    Problem.Rejected -> R.string.error_rejected
    Problem.Service -> R.string.error_service
    Problem.Connection -> R.string.error_connection
    Problem.Incomplete -> R.string.error_incomplete
    Problem.EmptyResponse -> R.string.error_empty
    Problem.Camera -> R.string.error_camera
    Problem.Permission -> R.string.error_permission
    Problem.Export -> R.string.error_export
    Problem.ModelChanged -> R.string.error_model_changed
    Problem.MissingKey -> R.string.error_missing_key
    Problem.ModelUnavailable -> R.string.error_model_unavailable
    Problem.QuotaOrBilling -> R.string.error_billing_or_quota
    Problem.ProviderAccess -> R.string.error_provider_access
    Problem.ImageProbeMismatch -> R.string.error_image_probe
}


internal val ThemeMode.textRes get() = when (this) {
    ThemeMode.System -> R.string.theme_system
    ThemeMode.Light -> R.string.theme_light
    ThemeMode.Dark -> R.string.theme_dark
}

internal val DirectionEvidence.textRes get() = when (this) {
    DirectionEvidence.Script -> R.string.direction_script
    DirectionEvidence.Readability -> R.string.direction_readability
    DirectionEvidence.Classical -> R.string.direction_classical
    DirectionEvidence.Tiles -> R.string.tiles
    DirectionEvidence.Whole -> R.string.whole
}

internal val Stage.workingRes get() = when (this) {
    Stage.Corners -> R.string.working_corners
    Stage.Perspective -> R.string.working_perspective
    Stage.Orientation -> R.string.working_orientation
    else -> R.string.working_analysis
}
