// Both OD inspectors display the same model quantities at a native sample.
const atomCountFormat = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 4});

function formatMeasuredSample(sample, absolute, step, unit) {
  if (!Number.isFinite(sample.x) || !Number.isFinite(sample.y)) return 'No measured point at this frequency';
  const reading = absolute
    ? 'T '+formatSig4(100*sample.y)+'% · OD '+formatSig4(sample.depth)
    : 'Relative signal '+formatSig4(sample.y);
  return formatCoord(sample.x,step)+' '+unit+' · '+reading;
}

function renderOdReadings(dl, {od0, odEff, nEff, transmission, effective}) {
  if (!dl.firstElementChild) {
    dl.innerHTML = `
      <dt>Weak-probe OD<sub>0</sub></dt><dd data-quantity="od0"></dd>
      <dt>Effective OD<sub>eff</sub></dt><dd data-quantity="odEff"></dd>
      <dt>Probe atoms N<sub>eff</sub></dt><dd data-quantity="nEff"></dd>
      <dt>Transmission T</dt><dd data-quantity="transmission"></dd>`;
  }
  const set = (key, value) => {
    const field = dl.querySelector('[data-quantity="'+key+'"]');
    field.textContent = value ?? '—';
    if (value == null) field.setAttribute('aria-label', 'Unavailable for this model');
    else field.removeAttribute('aria-label');
  };
  // Only a declared weak-probe limit permits collapsing native, identical
  // depths. Keep both for unknown/finite inputs and unavailable samples.
  const duplicate = effective === false && Number.isFinite(od0) && od0 === odEff;
  const depth = dl.querySelector('[data-quantity="odEff"]');
  depth.previousElementSibling.hidden = depth.hidden = duplicate;
  set('od0', Number.isFinite(od0) ? formatSig4(od0) : null);
  set('odEff', Number.isFinite(odEff) ? formatSig4(odEff) : null);
  set('nEff', Number.isFinite(nEff) ? atomCountFormat.format(cleanZero(nEff)) : null);
  set('transmission', Number.isFinite(transmission) ? formatSig4(100 * transmission) + '%' : null);
}
