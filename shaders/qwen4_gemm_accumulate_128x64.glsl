		if (params.tokens - token_base <= 16u) {
			[[unroll]] for (uint kstep = 0u; kstep < SLOTS_PER_GROUP; ++kstep) {
				vec2 w[8];
				[[unroll]] for (int i = 0; i < 8; ++i) {
					w[i] = tile_w[(row_group + uint(i) * 16u) * ROW_SLOTS + kstep];
				}
				vec2 x0 = tile_x[token_group * ROW_SLOTS + kstep];
				[[unroll]] for (int i = 0; i < 8; ++i) {
					acc[i][0] = fma(w[i].x, x0.x, acc[i][0]);
					acc[i][0] = fma(w[i].y, x0.y, acc[i][0]);
				}
			}
		} else if (params.tokens - token_base <= 32u) {
			[[unroll]] for (uint kstep = 0u; kstep < SLOTS_PER_GROUP; ++kstep) {
				vec2 w[8];
				[[unroll]] for (int i = 0; i < 8; ++i) {
					w[i] = tile_w[(row_group + uint(i) * 16u) * ROW_SLOTS + kstep];
				}
				vec2 x0 = tile_x[token_group * ROW_SLOTS + kstep];
				vec2 x1 = tile_x[(token_group + 16u) * ROW_SLOTS + kstep];
				[[unroll]] for (int i = 0; i < 8; ++i) {
					acc[i][0] = fma(w[i].x, x0.x, acc[i][0]);
					acc[i][0] = fma(w[i].y, x0.y, acc[i][0]);
					acc[i][1] = fma(w[i].x, x1.x, acc[i][1]);
					acc[i][1] = fma(w[i].y, x1.y, acc[i][1]);
				}
			}
		} else {
			[[unroll]] for (uint kstep = 0u; kstep < SLOTS_PER_GROUP; ++kstep) {
				vec2 w[8];
				vec2 x[4];
				[[unroll]] for (int i = 0; i < 8; ++i) {
					w[i] = tile_w[(row_group + uint(i) * 16u) * ROW_SLOTS + kstep];
				}
				[[unroll]] for (int j = 0; j < 4; ++j) {
					x[j] = tile_x[(token_group + uint(j) * 16u) * ROW_SLOTS + kstep];
				}
				[[unroll]] for (int i = 0; i < 8; ++i) {
					[[unroll]] for (int j = 0; j < 4; ++j) {
						acc[i][j] = fma(w[i].x, x[j].x, acc[i][j]);
						acc[i][j] = fma(w[i].y, x[j].y, acc[i][j]);
					}
				}
			}
		}
