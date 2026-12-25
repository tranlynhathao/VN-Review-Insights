| File | What it shows |
|---|---|
| `make_method.py` | Writes both draw.io sources; edit the layout here |
| `method.drawio`, `method.svg` | How the tagger is made and how the page reads reviews (wide) |
| `method-narrow.drawio`, `method-narrow.svg` | The same, one column, for narrow screens |

Both exports have an opaque white background, so they read in dark mode too. Rebuild after a change:

```bash
python docs/diagrams/make_method.py
for n in method method-narrow; do drawio -x -f svg --theme light -b 10 -o docs/diagrams/$n.svg docs/diagrams/$n.drawio; done
```

Icons in `icons/` come from [Tabler Icons](https://tabler.io/icons) 3.31.0 (MIT).
