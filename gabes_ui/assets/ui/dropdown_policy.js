// Add presentation hints to the existing trigger. Leave the text and the
// native popover in place for screen readers, keyboard access and AppTest.
const conditionLabel = '.st-key-gabes_conditions_options [data-testid="stPopoverButton"] p';
function describeCondition(label) {
  const text = label.textContent.trim();
  const [title, ...parts] = text.split(text.includes(' | ') ? ' | ' : ' · ');
  if (parts.length) {
    label.dataset.heading = title;
    label.dataset.summary = parts.join(' · ');
  } else {
    delete label.dataset.heading;
    delete label.dataset.summary;
  }
  if (title === 'Atom') label.dataset.glyph = 'atom';
  else if (/(^| )Beams?$/.test(title)) label.dataset.glyph = 'beam';
  else delete label.dataset.glyph;
}

// Native Streamlit selectboxes are choice controls. Keep their keyboard
// navigation while closing the text-search editor for these short option lists.
const dropdownInput = '[data-testid="stSelectbox"] input[role="combobox"]';

export default function mountDropdownPolicy({parentElement}) {
  const marker = parentElement.querySelector('.dropdown-policy');
  if (!marker) return;
  marker._cleanup?.();

  function prepare(input) {
    input.readOnly = true;
    input.setAttribute('inputmode', 'none');
    input.setAttribute('aria-autocomplete', 'none');
  }
  function target(event) {
    return event.target?.matches?.(dropdownInput);
  }
  function stopText(event) {
    if (!target(event)) return;
    event.preventDefault();
    event.stopPropagation();
  }
  function keydown(event) {
    if (!target(event)) return;
    const textKey = event.key.length === 1 && event.key !== ' ';
    const deletion = event.key === 'Backspace' || event.key === 'Delete';
    // Preserve shortcuts such as Tab, Escape and copy, but never paste/search.
    const paste = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'v';
    if ((!event.ctrlKey && !event.metaKey && !event.altKey && textKey) || deletion || paste) {
      stopText(event);
    }
  }
  // Streamlit mounts widgets in panels and portals. Inspect only newly added
  // elements after the first scan, including a combobox inserted on its own.
  function prepareElement(node) {
    if (node.matches(dropdownInput)) prepare(node);
    else if (node.matches(conditionLabel)) describeCondition(node);
  }
  const targets = dropdownInput + ',' + conditionLabel;
  const observer = new MutationObserver(records => {
    for (const record of records) {
      const target = record.type === 'characterData' ? record.target.parentElement : record.target;
      if (target?.matches?.(conditionLabel)) describeCondition(target);
      for (const node of record.addedNodes) {
        if (node.nodeType !== 1) continue;
        prepareElement(node);
        if (node.firstElementChild) node.querySelectorAll(targets).forEach(prepareElement);
      }
    }
  });
  observer.observe(document.body, {childList:true, characterData:true, subtree:true});
  document.addEventListener('keydown', keydown, true);
  for (const type of ['beforeinput', 'paste', 'drop']) {
    document.addEventListener(type, stopText, true);
  }
  document.querySelectorAll(targets).forEach(prepareElement);
  const cleanup = () => {
    observer.disconnect();
    document.removeEventListener('keydown', keydown, true);
    for (const type of ['beforeinput', 'paste', 'drop']) {
      document.removeEventListener(type, stopText, true);
    }
  };
  marker._cleanup = cleanup;
  return cleanup;
}
