Colocation algorithm
====================

For a given day, the colocation routine (``core_coloc``) matches each
Sentinel-1 WV OCN measurement with the altimeter observations closest in
space and time:

1. **SAR discovery** — glob the ESA Level-2 WV SAFE products
   (``<sat>_WV_OCN__2S/<year>/<doy>/*.SAFE``) for the day and load all
   ``measurement/*.nc`` files into a single xarray Dataset (``step_0``).
2. **Temporal pre-selection** — select altimeter files whose time coverage
   overlaps ``[D-1, D+1]`` around the SAR acquisition (``step_1``), then
   read them and build a scipy ``cKDTree`` of the altimeter tracks in
   3D (lat/lon converted to unit-sphere XYZ).
3. **Geographic matching** — for each WV measurement, keep altimeter points
   within ``delta_dist_km`` (Haversine distance) (``step_2``).
4. **Temporal matching** — among the geographic matches, keep points within
   ``delta_t_minutes`` of the WV measurement time (``step_3``). The point
   closest in time gives ``hs_alti_closest`` (with ``delta_t_closest`` and
   ``delta_d_closest``). All the points of the space/time window are also
   summarized, so that the altimeter sea state is representative of a sea
   surface comparable to the WV imagette (a track segment up to
   2 × ``delta_dist_km`` long instead of a single 1 Hz point):
   ``hs_alti_mean``, ``hs_alti_median``, ``hs_alti_std`` (ddof=1, NaN with
   fewer than 2 points) and ``hs_alti_count`` (number of finite Hs values).
5. **Merge & save** — merge the matched altimeter variables (e.g.
   ``swh_denoised`` for CCI, ``swh_adjusted_denoised`` for C3S interim, whose
   ``swh_denoised`` is not bias corrected, ``VAVH`` for CMEMS) with the WV variables into
   one Dataset and write the daily NetCDF plus a ``.lst`` file listing the
   altimeter files used per WV measurement.

The figures below illustrate the pipeline for the two altimeter sources
(CCI SeaState L2P and CMEMS WAVE L3 NRT).

CCI SeaState L2P
----------------

.. image:: figures/cci/step1.png
   :alt: CCI pipeline, step 1
   :width: 400px

.. image:: figures/cci/step2.png
   :alt: CCI pipeline, step 2
   :width: 400px

.. image:: figures/cci/step3.png
   :alt: CCI pipeline, step 3
   :width: 400px

.. image:: figures/cci/step4.png
   :alt: CCI pipeline, step 4
   :width: 400px

.. image:: figures/cci/step5.png
   :alt: CCI pipeline, step 5
   :width: 400px

.. image:: figures/cci/step6.png
   :alt: CCI pipeline, step 6
   :width: 400px

.. image:: figures/cci/step7.png
   :alt: CCI pipeline, step 7
   :width: 400px

CMEMS WAVE L3 NRT
-----------------

.. image:: figures/cmems/step1.png
   :alt: CMEMS pipeline, step 1
   :width: 400px

.. image:: figures/cmems/step2.png
   :alt: CMEMS pipeline, step 2
   :width: 400px

.. image:: figures/cmems/step3.png
   :alt: CMEMS pipeline, step 3
   :width: 400px

.. image:: figures/cmems/step4.png
   :alt: CMEMS pipeline, step 4
   :width: 400px

.. image:: figures/cmems/step5.png
   :alt: CMEMS pipeline, step 5
   :width: 400px

.. image:: figures/cmems/step6.png
   :alt: CMEMS pipeline, step 6
   :width: 400px

.. image:: figures/cmems/step7.png
   :alt: CMEMS pipeline, step 7
   :width: 400px
