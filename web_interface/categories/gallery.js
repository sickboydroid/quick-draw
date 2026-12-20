const grid = document.querySelector('.gallery-grid');
const search = document.querySelector('.gallery-search');
const count = document.querySelector('.gallery-count');

try {
  const response = await fetch('../examples/manifest.json');
  if (!response.ok) throw new Error('Unable to load the category examples');

  const {examples} = await response.json();
  const categories = Object.keys(examples).sort((a, b) => a.localeCompare(b));
  const fragment = document.createDocumentFragment();
  const cards = categories.map(category => {
    const card = document.createElement('li');
    card.className = 'gallery-card';

    const image = document.createElement('img');
    image.loading = 'lazy';
    image.decoding = 'async';
    image.width = image.height = 64;
    image.alt = '';
    image.src = `../examples/${encodeURIComponent(category)}.png`;

    const label = document.createElement('span');
    label.textContent = category;
    card.append(image, label);
    fragment.append(card);

    return {card, category: category.toLowerCase()};
  });
  grid.append(fragment);

  function filter() {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    for (const {card, category} of cards) {
      const matches = category.includes(query);
      card.hidden = !matches;
      if (matches) visible++;
    }
    count.textContent = query
      ? `Showing ${visible} of ${cards.length} categories`
      : `${cards.length} categories`;
  }

  search.disabled = false;
  search.addEventListener('input', filter);
  filter();
} catch (error) {
  count.textContent = 'Unable to load categories. Reload to try again.';
  console.error(error);
}
