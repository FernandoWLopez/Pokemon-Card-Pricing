/**
 * 1-click marketplace deep-link builders:
 * - TCGplayer direct product page (when productId is known) or filtered search
 * - eBay Sold & Completed listings
 * - PriceCharting price lookup
 * - Cardmarket search
 */

function compactQuery(parts) {
  return parts
    .filter((p) => p != null && String(p).trim().length > 0)
    .map((p) => String(p).trim())
    .join(' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function buildTcgplayerUrl({ productId, name, localId, setName } = {}) {
  if (productId && Number.isFinite(Number(productId)) && Number(productId) > 0) {
    return `https://www.tcgplayer.com/product/${Number(productId)}`;
  }
  const q = compactQuery([name, localId, setName]);
  return `https://www.tcgplayer.com/search/pokemon/product?productLineName=pokemon&q=${encodeURIComponent(q)}&view=grid`;
}

export function buildEbaySoldUrl({ name, localId, setName, finish } = {}) {
  const finishHint =
    finish === '1st-edition-holofoil' || finish === '1st-edition'
      ? '1st Edition'
      : finish === 'reverse-holofoil'
        ? 'Reverse Holo'
        : '';
  const q = compactQuery(['Pokemon', name, localId, setName, finishHint]);
  return `https://www.ebay.com/sch/i.html?_nkw=${encodeURIComponent(q)}&LH_Sold=1&LH_Complete=1&_sop=13`;
}

export function buildPriceChartingUrl({ name, localId, setName } = {}) {
  const q = compactQuery(['Pokemon', name, localId, setName]);
  return `https://www.pricecharting.com/search-products?q=${encodeURIComponent(q)}&type=prices`;
}

export function buildCardmarketUrl({ name, localId } = {}) {
  const q = compactQuery([name, localId]);
  return `https://www.cardmarket.com/en/Pokemon/Products/Search?searchString=${encodeURIComponent(q)}`;
}

export function buildDeepLinks(card = {}, pricingBundle = null, finish = null) {
  const finishData = finish && pricingBundle?.byFinish?.[finish] ? pricingBundle.byFinish[finish] : null;
  const productId = finishData?.tcgplayerProductId || pricingBundle?.tcgplayerProductId || null;
  const payload = {
    productId,
    name: card.name || '',
    localId: card.localId || '',
    setName: card.setName || '',
    finish: finish || card.finish || '',
  };
  return {
    tcgplayer: buildTcgplayerUrl(payload),
    ebaySold: buildEbaySoldUrl(payload),
    priceCharting: buildPriceChartingUrl(payload),
    cardmarket: buildCardmarketUrl(payload),
  };
}
