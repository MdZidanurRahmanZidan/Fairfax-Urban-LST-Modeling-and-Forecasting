// Export all 13 Fairfax CNN predictor rasters, 2013–2025 on the benchmark grid.
// Paste the entire file into the Earth Engine Code Editor.
var YEARS = [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
var GRID_TRANSFORM = [30, 0, -2415585, 0, -30, 3314805];

var roi = ee.FeatureCollection('TIGER/2018/Counties')
  .filter(ee.Filter.eq('GEOID', '51059')).geometry();
function exportPredictors(year) {
  if (!Number.isInteger(year) || year < 2013 || year > 2025) {
    throw new Error('Choose a Landsat 8/9 year between 2013 and 2025.');
  }
  var start = ee.Date.fromYMD(year, 6, 1);
  var end = ee.Date.fromYMD(year, 9, 1);
  var opticalBands = ['SR_B2', 'SR_B4', 'SR_B5', 'SR_B6', 'ST_B10'];
  var scenes = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterBounds(roi)
    .filterDate(start, end)
    .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'))
    .select(opticalBands.concat(['QA_PIXEL', 'QA_RADSAT']),
      ['blue', 'red', 'nir', 'swir', 'thermal', 'QA_PIXEL', 'QA_RADSAT']);

  function index(first, second, name) {
    var denominator = first.add(second);
    return first.subtract(second).divide(denominator)
      .updateMask(denominator.abs().gt(0.01)).rename(name);
  }

  function makeOpticalPredictors(img) {
    var refl = img.select(['blue', 'red', 'nir', 'swir']).multiply(0.0000275).add(-0.2);
    var blue = refl.select('blue');
    var red = refl.select('red');
    var nir = refl.select('nir');
    var swir = refl.select('swir');
    var thermalAvailability = img.select('thermal').mask();
    var ndvi = index(nir, red, 'NDVI');
    var ndbi = index(swir, nir, 'NDBI');
    var denominator = nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1);
    var evi = nir.subtract(red).multiply(2.5).divide(denominator)
      .updateMask(denominator.abs().gt(0.01)).rename('EVI');
    var clear = img.select('QA_PIXEL').bitwiseAnd(63).eq(0)
      .and(img.select('QA_RADSAT').eq(0));

    // Preserve the same availability mask as the original summer composites.
    return ee.Image.cat([ndvi, ndbi, evi]).updateMask(clear)
      .updateMask(thermalAvailability).updateMask(ndvi.mask()).updateMask(ndbi.mask());
  }

  function annualBand(path, name) {
    return ee.Image(ee.ImageCollection(path).filter(ee.Filter.eq('year', year)).first())
      .select([0], [name]);
  }

  var nlcd = 'projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/';
  var landCover = annualBand(nlcd + 'LANDCOVER', 'LANDCOVER');
  landCover = landCover.updateMask(landCover.gt(0).and(landCover.lte(95)));

  var impervious = year === 2025
    ? ee.Image('projects/YOUR_PROJECT/assets/Fairfax_Annual_NLCD_2025_Fractional_Impervious')
      .select([0], ['IMPERVIOUS_PCT'])
    : annualBand(nlcd + 'FRACTIONAL_IMPERVIOUS_SURFACE', 'IMPERVIOUS_PCT');
  impervious = impervious.updateMask(impervious.gte(0).and(impervious.lte(100)));

  var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
  var predictors = scenes.map(makeOpticalPredictors).median()
    .addBands(landCover).addBands(impervious)
    .addBands(dem.rename('ELEVATION_M'))
    .addBands(ee.Terrain.slope(dem).rename('SLOPE_DEG'));
  // A radius-four patch needs four neighboring cells on each side.
  var region = roi.buffer(200);
  var name = 'Fairfax_CNN_Predictors_' + year;
  var noData = -9999;
  Export.image.toDrive({
    image: predictors.toFloat().unmask(noData, false),
    description: name,
    folder: 'Fairfax_CNN_2013_2025',
    fileNamePrefix: name,
    region: region,
    crs: 'EPSG:5070',
    crsTransform: GRID_TRANSFORM,
    maxPixels: 1e8,
    fileFormat: 'GeoTIFF',
    formatOptions: {noData: noData}
  });
}

YEARS.forEach(exportPredictors);
print('CNN predictor exports ready in Tasks', YEARS.length);
