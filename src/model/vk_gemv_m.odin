package model

import "../tensor"

@(private)
Vk_Gemv_M_Shaders :: struct {
	variable: string,
	fixed:    [4]string,
}

@(private)
vk_gemv_m_shaders :: proc "contextless" ($format: string) -> Vk_Gemv_M_Shaders {
	name := "qwen4_gemv_m_" + format + ".spv"
	when format == "q4_k" || format == "q5_k" || format == "q6_k" {
		name = "lfm3_gemv_m_" + format + ".spv"
	}
	return {
		variable = name,
		fixed = {
			"gemv_" + format + "_m2.spv", "gemv_" + format + "_m3.spv",
			"gemv_" + format + "_m4.spv", "gemv_" + format + "_m5.spv",
		},
	}
}

@(private)
VK_GEMV_M_SHADERS := #partial [tensor.DType]Vk_Gemv_M_Shaders{
	.F32     = vk_gemv_m_shaders("f32"),
	.BF16    = vk_gemv_m_shaders("bf16"),
	.F16     = vk_gemv_m_shaders("f16"),
	.Q8_0    = vk_gemv_m_shaders("q8_0"),
	.Q4_0    = vk_gemv_m_shaders("q4_0"),
	.Q4_1    = vk_gemv_m_shaders("q4_1"),
	.Q5_0    = vk_gemv_m_shaders("q5_0"),
	.Q5_1    = vk_gemv_m_shaders("q5_1"),
	.Q2_0    = vk_gemv_m_shaders("q2_0"),
	.Q2_K    = vk_gemv_m_shaders("q2_k"),
	.Q3_K    = vk_gemv_m_shaders("q3_k"),
	.Q4_K    = vk_gemv_m_shaders("q4_k"),
	.Q5_K    = vk_gemv_m_shaders("q5_k"),
	.Q6_K    = vk_gemv_m_shaders("q6_k"),
	.IQ4_NL  = vk_gemv_m_shaders("iq4_nl"),
	.IQ4_XS  = vk_gemv_m_shaders("iq4_xs"),
	.IQ3_XXS = vk_gemv_m_shaders("iq3_xxs"),
	.IQ3_S   = vk_gemv_m_shaders("iq3_s"),
	.IQ2_XXS = vk_gemv_m_shaders("iq2_xxs"),
	.IQ2_XS  = vk_gemv_m_shaders("iq2_xs"),
	.IQ2_S   = vk_gemv_m_shaders("iq2_s"),
	.IQ1_S   = vk_gemv_m_shaders("iq1_s"),
	.IQ1_M   = vk_gemv_m_shaders("iq1_m"),
}

@(private)
vk_gemv_m_lds_shaders :: proc "contextless" ($format: string) -> [4]string {
	return {
		"gemv_" + format + "_lds_m2.spv", "gemv_" + format + "_lds_m3.spv",
		"gemv_" + format + "_lds_m4.spv", "gemv_" + format + "_lds_m5.spv",
	}
}

// VK_GEMV_M_LDS names widths 2..5 of the LDS-staged multi-column GEMV of the
// formats that have one: VK_GEMV_M_LDS_ROWS rows per workgroup, activations
// staged in 256-value K blocks, so K must be a multiple of 256.
@(private)
VK_GEMV_M_LDS := #partial [tensor.DType][4]string{
	.Q4_K    = vk_gemv_m_lds_shaders("q4_k"),
	.Q5_K    = vk_gemv_m_lds_shaders("q5_k"),
	.Q6_K    = vk_gemv_m_lds_shaders("q6_k"),
	.Q8_0    = vk_gemv_m_lds_shaders("q8_0"),
	.IQ4_XS  = vk_gemv_m_lds_shaders("iq4_xs"),
	.IQ3_XXS = vk_gemv_m_lds_shaders("iq3_xxs"),
	.Q2_0    = vk_gemv_m_lds_shaders("q2_0"),
}

@(private, rodata)
VK_GEMV_M_GATE_UP_Q4_K_LDS := [4]string{
	"gemv_gate_up_q4_k_lds_m2.spv", "gemv_gate_up_q4_k_lds_m3.spv",
	"gemv_gate_up_q4_k_lds_m4.spv", "gemv_gate_up_q4_k_lds_m5.spv",
}

// Rows one workgroup of an LDS-staged dense GEMV-M kernel covers, and of the
// fused gate/up kernel (one output row per eight lanes).
@(private)
VK_GEMV_M_LDS_ROWS :: 16
@(private)
VK_GEMV_M_LDS_GATE_UP_ROWS :: 8
