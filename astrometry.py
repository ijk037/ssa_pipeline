import numpy as np


class AstrometricSolver:
    """
    Simulates plate-solving using Astrometry.net workflows to convert image-plane
    (pixel) coordinates into Right Ascension (RA) and Declination (DEC) inertial coordinates.

    Uses standard World Coordinate System (WCS) tangent plane projection (Gnomonic projection).
    """

    def __init__(self, ra_center=280.0, dec_center=-25.0, pixel_scale=2.5, roll=15.0, image_size=256):
        """
        Args:
            ra_center:   Right Ascension of image center (deg)
            dec_center:  Declination of image center (deg)
            pixel_scale: Plate scale in arcseconds per pixel (e.g. 2.5 arcsec/px for Celestron RASA 11)
            roll:        Position angle of the camera Y-axis relative to North (deg)
            image_size:  Size of square image in pixels
        """
        self.ra0 = np.radians(ra_center)
        self.dec0 = np.radians(dec_center)
        self.scale = np.radians(pixel_scale / 3600.0)  # Convert arcsec/px to rad/px
        self.roll = np.radians(roll)
        self.xc = image_size / 2.0
        self.yc = image_size / 2.0

    def pixel_to_radec(self, col, row):
        """
        Convert (col, row) pixel coordinates to (RA, DEC) in degrees.

        Args:
            col: pixel column (x)
            row: pixel row (y)

        Returns:
            ra:  Right Ascension in degrees [0, 360)
            dec: Declination in degrees [-90, 90]
        """
        # Centered pixel offsets
        dx = col - self.xc
        dy = self.yc - row  # Image row 0 is top, celestial y increases up

        # Rotate by camera roll angle to align with equatorial North
        # (x_rot, y_rot) align with standard tangent plane axes (xi, eta)
        xi = self.scale * (dx * np.cos(self.roll) - dy * np.sin(self.roll))
        eta = self.scale * (dx * np.sin(self.roll) + dy * np.cos(self.roll))

        # Gnomonic projection formulas (tangent plane to sphere)
        rho = np.sqrt(xi**2 + eta**2)
        if rho == 0:
            return np.degrees(self.ra0), np.degrees(self.dec0)

        c = np.arctan(rho)

        dec = np.arcsin(np.cos(c) * np.sin(self.dec0) + (eta * np.sin(c) * np.cos(self.dec0)) / rho)

        denom = rho * np.cos(self.dec0) * np.cos(c) - eta * np.sin(self.dec0) * np.sin(c)
        ra_diff = np.arctan2(xi * np.sin(c), denom)
        ra = self.ra0 + ra_diff

        # Normalise RA to [0, 2pi)
        ra = ra % (2 * np.pi)

        return np.degrees(ra), np.degrees(dec)

    def radec_to_pixel(self, ra, dec):
        """
        Convert (RA, DEC) in degrees back to (col, row) pixel coordinates
        using inverse gnomonic projection.
        """
        ra_rad = np.radians(ra)
        dec_rad = np.radians(dec)

        # Gnomonic projection to tangent plane
        cos_d = np.cos(dec_rad)
        sin_d = np.sin(dec_rad)
        cos_d0 = np.cos(self.dec0)
        sin_d0 = np.sin(self.dec0)
        cos_ra_diff = np.cos(ra_rad - self.ra0)
        sin_ra_diff = np.sin(ra_rad - self.ra0)

        H = sin_d * sin_d0 + cos_d * cos_d0 * cos_ra_diff
        if H <= 0:
            return None  # behind the camera

        xi = (cos_d * sin_ra_diff) / H
        eta = (sin_d * cos_d0 - cos_d * sin_d0 * cos_ra_diff) / H

        # Scale back to pixels
        # Solve system:
        # xi = scale * (dx * cos(roll) - dy * sin(roll))
        # eta = scale * (dx * sin(roll) + dy * cos(roll))
        # -> dx = (xi * cos(roll) + eta * sin(roll)) / scale
        # -> dy = (-xi * sin(roll) + eta * cos(roll)) / scale
        dx = (xi * np.cos(self.roll) + eta * np.sin(self.roll)) / self.scale
        dy = (-xi * np.sin(self.roll) + eta * np.cos(self.roll)) / self.scale

        col = self.xc + dx
        row = self.yc - dy

        return col, row

    def radec_to_los(self, ra, dec):
        """
        Convert RA and DEC angles (in degrees) to a 3D unit line-of-sight vector.

        Returns:
            np.array shape (3,) vector in ECI frame
        """
        ra_rad = np.radians(ra)
        dec_rad = np.radians(dec)
        cos_d = np.cos(dec_rad)
        return np.array([
            cos_d * np.cos(ra_rad),
            cos_d * np.sin(ra_rad),
            np.sin(dec_rad)
        ])


if __name__ == "__main__":
    solver = AstrometricSolver()
    ra, dec = solver.pixel_to_radec(100, 150)
    col, row = solver.radec_to_pixel(ra, dec)
    print(f"Roundtrip check: input=(100, 150), output=({col:.2f}, {row:.2f})")
