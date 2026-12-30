// Fairfax annual model samples with weather matched to valid Landsat observations.
// Run this script once to create 26 annual export tasks, then submit them in Tasks.
// Develop on 2000–2025. Keep the 2026 summer for final evaluation.
var FIRST_YEAR = 2000;
var LAST_YEAR = 2025;
var REQUESTED_SAMPLES = 5000;
var SAMPLE_SEED = 590;

var roi = ee.FeatureCollection('TIGER/2018/Counties')
  .filter(ee.Filter.eq('GEOID', '51059')).geometry();
var albersMeters = ee.Projection('EPSG:5070');
var grid = ee.Projection('EPSG:5070', [30, 0, -2415585, 0, -30, 3314805]);

if (FIRST_YEAR < 2000 || LAST_YEAR > 2025 || FIRST_YEAR > LAST_YEAR ||
    FIRST_YEAR % 1 !== 0 || LAST_YEAR % 1 !== 0) {
  throw new Error('Use whole years between 2000 and 2025.');
}

function exportYear(year) {
  var start = ee.Date.fromYMD(year, 6, 1);
  var end = ee.Date.fromYMD(year, 9, 1);
  var legacySensor = year < 2013;

  var landsatIds = legacySensor
    ? ['LANDSAT/LT05/C02/T1_L2', 'LANDSAT/LE07/C02/T1_L2']
    : ['LANDSAT/LC08/C02/T1_L2', 'LANDSAT/LC09/C02/T1_L2'];
  var opticalBands = legacySensor
    ? ['SR_B1', 'SR_B3', 'SR_B4', 'SR_B5', 'ST_B6']
    : ['SR_B2', 'SR_B4', 'SR_B5', 'SR_B6', 'ST_B10'];
  var scenes = ee.ImageCollection(landsatIds[0]).merge(ee.ImageCollection(landsatIds[1]))
    .filterBounds(roi)
    .filterDate(start, end)
    .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'))
    .select(opticalBands.concat(['QA_PIXEL', 'QA_RADSAT', 'ST_QA']),
      ['blue', 'red', 'nir', 'swir', 'thermal', 'QA_PIXEL', 'QA_RADSAT', 'ST_QA']);

  var era = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY').filterDate(start, end.advance(1, 'day'))
    .select(['temperature_2m', 'surface_solar_radiation_downwards_hourly',
             'volumetric_soil_water_layer_1']);
  var msPerHour = 3600000;

  function index(first, second, name) {
    var denominator = first.add(second);
    return first.subtract(second).divide(denominator)
      .updateMask(denominator.abs().gt(0.01)).rename(name);
  }

  function addWeather(img) {
    var timeInHours = ee.Number(img.get('system:time_start')).divide(msPerHour);
    var nearestHour = ee.Date(timeInHours.round().multiply(msPerHour));
    var solarHour = ee.Date(timeInHours.ceil().multiply(msPerHour));
    var weather = ee.Image(era.filterDate(nearestHour, nearestHour.advance(1, 'hour')).first());
    var sun = ee.Image(era.filterDate(solarHour, solarHour.advance(1, 'hour')).first());

    var refl = img.select(['blue', 'red', 'nir', 'swir']).multiply(0.0000275).add(-0.2);
    var blue = refl.select('blue');
    var red = refl.select('red');
    var nir = refl.select('nir');
    var swir = refl.select('swir');
    var lst = img.select('thermal').multiply(0.00341802).add(149).subtract(273.15).rename('LST_C');
    var air = weather.select('temperature_2m').subtract(273.15).rename('AIR_2M_C');
    var ndvi = index(nir, red, 'NDVI');
    var ndbi = index(swir, nir, 'NDBI');
    var denominator = nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1);
    var evi = nir.subtract(red).multiply(2.5).divide(denominator)
      .updateMask(denominator.abs().gt(0.01)).rename('EVI');
    var clear = img.select('QA_PIXEL').bitwiseAnd(63).eq(0)
      .and(img.select('QA_RADSAT').eq(0));

    return ee.Image.cat([
      lst, ndvi, ndbi, evi, air, lst.subtract(air).rename('LST_MINUS_AIR_C'),
      sun.select('surface_solar_radiation_downwards_hourly').divide(3600).rename('SHORTWAVE_W_M2'),
      weather.select('volumetric_soil_water_layer_1').rename('SOIL_MOISTURE_0_7CM')
    ]).updateMask(clear).updateMask(lst.mask())
      .updateMask(ndvi.mask()).updateMask(ndbi.mask());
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
  var observations = scenes.map(addWeather);
  var summer = observations.median()
    .addBands(observations.select('LST_C').count().rename('LST_OBS_COUNT'))
    .addBands(observations.select('LST_MINUS_AIR_C').count().rename('PAIRED_AIR_OBS_COUNT'))
    .addBands(landCover).addBands(impervious)
    .addBands(dem.rename('ELEVATION_M')).addBands(ee.Terrain.slope(dem).rename('SLOPE_DEG'))
    .addBands(ee.Image.pixelCoordinates(grid).rename(['grid_x', 'grid_y']));

  var samples = summer.sample({
    region: roi, projection: grid, numPixels: REQUESTED_SAMPLES, seed: SAMPLE_SEED,
    dropNulls: true, tileScale: 16, geometries: false
  }).map(function(feature) {
    // Use the grid indices to reconstruct the same grid-cell centers used for pixel extraction.
    var x = ee.Number(feature.get('grid_x')).multiply(30).subtract(2415585);
    var y = ee.Number(feature.get('grid_y')).multiply(-30).add(3314805);
    // x and y are already in Albers meters. The sampling affine was applied above.
    var point = ee.Geometry.Point([x, y], albersMeters).transform('EPSG:4326', 0.01);
    var coords = point.coordinates();
    return feature.set({
      year: year, sensor_group: legacySensor ? 'Landsat_5_7' : 'Landsat_8_9',
      longitude: coords.get(0), latitude: coords.get(1), easting_m: x, northing_m: y,
      impervious_source_year: year
    });
  });

  var taskName = 'Fairfax_Weather_Landsat_NLCD_' + year;
  Export.table.toDrive({
    collection: samples, description: taskName, folder: 'Fairfax_UrbanHeat_Research',
    fileNamePrefix: taskName, fileFormat: 'CSV',
    selectors: ['year', 'sensor_group', 'grid_x', 'grid_y', 'easting_m', 'northing_m',
      'longitude', 'latitude', 'LST_C', 'NDVI', 'NDBI', 'EVI', 'LANDCOVER', 'IMPERVIOUS_PCT',
      'AIR_2M_C', 'LST_MINUS_AIR_C', 'SHORTWAVE_W_M2', 'SOIL_MOISTURE_0_7CM',
      'ELEVATION_M', 'SLOPE_DEG', 'LST_OBS_COUNT', 'PAIRED_AIR_OBS_COUNT', 'impervious_source_year']
  });
}

for (var year = FIRST_YEAR; year <= LAST_YEAR; year++) {
  exportYear(year);
}
print('Annual Drive tasks created', LAST_YEAR - FIRST_YEAR + 1);
print('First and last export years', FIRST_YEAR, LAST_YEAR);
print('Requested samples per year (approximate)', REQUESTED_SAMPLES);
