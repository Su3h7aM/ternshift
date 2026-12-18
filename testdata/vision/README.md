# Vision fixtures

`test-1.jpeg` (640x488 JPEG, 97,449 bytes, SHA-256
`9b44a38a8416d5996cc0115654ba39be62b9d73e362070557f0da80b9ef48d51`)
is a crop-resized derivative of "Street sign in Astana, Kazakhstan" by Bgag
(2023-09-19), released under CC0 1.0 Universal (public domain dedication):

- Source page: https://commons.wikimedia.org/wiki/File:Street_sign_in_Astana_01.jpg
- Original: https://upload.wikimedia.org/wikipedia/commons/a/af/Street_sign_in_Astana_01.jpg
- License: https://creativecommons.org/publicdomain/zero/1.0/
- Author: Bgag (attribution not required under CC0)

The source photograph is 3813x2522. The committed fixture was resized to fill
640x488 from the center and re-encoded as JPEG; `smart_resize` turns it into
640x480, 300 merged tokens. The d1 vision tests use it because it is a clear
photo with visible lettering on a street sign, traffic lights and trees.
