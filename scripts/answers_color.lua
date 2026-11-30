-- Pandoc filter: typeset the <!-- answer --> ... <!-- /answer --> blocks in colour (LaTeX/PDF).
local COLOR = "0.0,0.32,0.62"  -- dark blue, RGB in [0, 1]

function Meta(meta)
  local def = pandoc.RawBlock("latex", "\\definecolor{answer}{rgb}{" .. COLOR .. "}")
  local hi = meta["header-includes"]
  if hi == nil then
    meta["header-includes"] = pandoc.MetaList({ pandoc.MetaBlocks({ def }) })
  else
    if hi.t ~= "MetaList" then hi = pandoc.MetaList({ hi }) end
    hi:insert(pandoc.MetaBlocks({ def }))
    meta["header-includes"] = hi
  end
  return meta
end

local function is_marker(el, closing)
  local pat = closing and "^<!%-%-%s*/answer%s*%-%->$" or "^<!%-%-%s*answer%s*%-%->$"
  return el.format == "html" and el.text:match(pat) ~= nil
end

-- The closing marker often ends up inside the last list item (no blank line before it),
-- so the colour is switched at the top level of the document: \endgroup goes right
-- after the top-level block that contains the closing marker.
function Pandoc(doc)
  local out = {}
  for _, b in ipairs(doc.blocks) do
    if b.t == "RawBlock" and is_marker(b, false) then
      table.insert(out, pandoc.RawBlock("latex", "\\begingroup\\color{answer}"))
    elseif b.t == "RawBlock" and is_marker(b, true) then
      table.insert(out, pandoc.RawBlock("latex", "\\endgroup"))
    else
      local found = false
      local strip = function(el)
        if is_marker(el, true) then found = true; return {} end
      end
      b = pandoc.walk_block(b, { RawInline = strip, RawBlock = strip })
      table.insert(out, b)
      if found then table.insert(out, pandoc.RawBlock("latex", "\\endgroup")) end
    end
  end
  doc.blocks = out
  return doc
end
