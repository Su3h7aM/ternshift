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
